"""Reproducible analysis of supplied repeated patient-group validation outputs.

All estimates are validation estimates. Resampling is independent within each
fixed split, followed by an equal-weight average of the three split metrics.
The same patient multiplicities are used for all models in a paired replicate.
"""
from pathlib import Path
import hashlib
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026)
MODELS = ('D', 'D8', 'DMA')
CLASSES = ('ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK')
MALIGNANT = (1, 2, 4)
BOOT_SEED, PERM_SEED = 314159, 271828
TASK_CLASSES = {'diagnosis': CLASSES, 'malignancy': ('benign', 'malignant'),
                'agegroup': ('0-29', '30-49', '50-69', '70+')}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')

def save_table(name, data):
    path = ROOT / 'results' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g')
    return path

def prediction_path(model, seed, task='diagnosis'):
    prefix = f'DMA_{task}' if model == 'DMA' else model
    return ROOT / 'predictions' / f'{prefix}_seed{seed}.csv'

def load_predictions(model, seed, task='diagnosis'):
    path = prediction_path(model, seed, task)
    frame = pd.read_csv(path, dtype={'img_id': str, 'patient_id': str})
    labels = TASK_CLASSES[task]
    required = {'img_id', 'patient_id', 'y_true', 'y_pred', *[f'prob_{c}' for c in labels]}
    if required - set(frame):
        raise ValueError(f'{path}: missing columns {required-set(frame)}')
    if len(frame) != 460 or frame.img_id.duplicated().any() or frame.patient_id.isna().any():
        raise ValueError(f'{path}: invalid rows/identifiers')
    if frame.img_id.str.contains('/', regex=False).any():
        raise ValueError(f'{path}: canonical img_id must be a basename')
    if 'seed' in frame and not (pd.to_numeric(frame.seed, errors='coerce') == seed).all():
        raise ValueError(f'{path}: seed mismatch')
    if 'split' in frame and not frame.split.isin(['validation', 'val', 'valid']).all():
        raise ValueError(f'{path}: not a validation prediction file')
    for col in ['y_true', 'y_pred']:
        numeric = pd.to_numeric(frame[col], errors='raise')
        if not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError(f'{path}: noninteger class index')
        frame[col] = numeric.astype(int)
    valid = frame.y_true.ge(0)
    if not frame.loc[valid, 'y_true'].between(0, len(labels)-1).all() or not frame.y_pred.between(0, len(labels)-1).all():
        raise ValueError(f'{path}: invalid class index')
    probability = frame[[f'prob_{c}' for c in labels]].to_numpy(float)
    if (not np.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any()
            or not np.allclose(probability.sum(1), 1, atol=2e-6, rtol=0)):
        raise ValueError(f'{path}: invalid probabilities')
    if not np.array_equal(probability.argmax(1), frame.y_pred.to_numpy()):
        raise ValueError(f'{path}: argmax does not match y_pred')
    if 'true_label' in frame and not (frame.loc[valid, 'true_label'].to_numpy() == np.asarray(labels)[frame.loc[valid, 'y_true']]).all():
        raise ValueError(f'{path}: class mapping mismatch')
    return frame.sort_values('img_id', kind='stable').reset_index(drop=True)

def load_diagnosis_splits():
    out = []
    for seed in SEEDS:
        frames = {m: load_predictions(m, seed) for m in MODELS}
        reference = frames['D']
        for m in MODELS:
            for col in ['img_id', 'patient_id', 'y_true']:
                if not np.array_equal(frames[m][col], reference[col]):
                    raise ValueError(f'{seed}: {m} differs on {col}')
        out.append(frames)
    return out

def cm_metrics(cm):
    """Vectorized fixed-label metrics; undefined class recall/specificity is NaN."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, predicted = cm.sum(-1), cm.sum(-2)
    total = cm.sum((-2, -1))
    def divide(a, b, fill=np.nan):
        result = np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), fill, dtype=float)
        return np.divide(a, b, out=result, where=np.asarray(b) != 0)
    recall = divide(tp, support)
    precision = divide(tp, predicted, 0.)
    f1 = divide(2*tp, support+predicted, 0.)
    tn = total[..., None] - support - predicted + tp
    specificity = divide(tn, total[..., None]-support)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ba = np.nanmean(recall, axis=-1)
    return {'accuracy': divide(tp.sum(-1), total), 'balanced_accuracy': ba,
            'macro_f1': f1.mean(-1), 'recall': recall, 'precision': precision,
            'f1': f1, 'specificity': specificity, 'support': support,
            'tp': tp, 'fn': support-tp, 'fp': predicted-tp, 'tn': tn}

def cm_for(frame, k):
    valid = frame.y_true.ge(0)
    return confusion_matrix(frame.loc[valid, 'y_true'], frame.loc[valid, 'y_pred'], labels=np.arange(k))

def point_metrics(frame, task='diagnosis'):
    labels = TASK_CLASSES[task]
    valid = frame.y_true.ge(0)
    values = cm_metrics(cm_for(frame, len(labels)))
    prob = frame.loc[valid, [f'prob_{c}' for c in labels]].to_numpy(float)
    truth = frame.loc[valid, 'y_true'].to_numpy()
    # Independent binary AUCs permit explicit handling of a missing class.
    aucs = [roc_auc_score(truth == k, prob[:, k]) if len(np.unique(truth == k)) == 2 else np.nan for k in range(len(labels))]
    return {key: float(values[key]) for key in ['accuracy', 'balanced_accuracy', 'macro_f1']} | {
        'macro_auc': float(np.nanmean(aucs)), 'class_auc': aucs,
        'rows': int(valid.sum()), 'patients': int(frame.loc[valid, 'patient_id'].nunique())}

def group_cms(frame, k, cluster=True):
    valid = frame.y_true.ge(0)
    d = frame.loc[valid]
    groups = d.patient_id.to_numpy() if cluster else np.arange(len(d)).astype(str)
    unique, inverse = np.unique(groups, return_inverse=True)
    matrix = np.zeros((len(unique), k*k), dtype=float)
    np.add.at(matrix, (inverse, d.y_true.to_numpy()*k+d.y_pred.to_numpy()), 1)
    return unique, matrix

def diagnosis_bootstrap(repetitions=10000, cluster=True, cache=True):
    """Return (seed, replicate, model, true, predicted) paired count matrices."""
    splits = load_diagnosis_splits()
    inputs = {str(prediction_path(m, s).relative_to(ROOT)): sha256(prediction_path(m, s)) for m in MODELS for s in SEEDS}
    cache_path = ROOT / 'results/resampling' / f'diagnosis_{"patient" if cluster else "image"}_{repetitions}.npz'
    identity = json.dumps({'inputs': inputs, 'seed': BOOT_SEED, 'repetitions': repetitions, 'cluster': cluster}, sort_keys=True)
    if cache and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as saved:
            if str(saved['identity']) == identity:
                return saved['counts']
    results = np.zeros((3, repetitions, 3, 6, 6), dtype=float)
    for si, frames in enumerate(splits):
        grouped = [group_cms(frames[m], 6, cluster)[1] for m in MODELS]
        matrix = np.stack(grouped, axis=1).reshape(len(grouped[0]), -1)
        n = len(matrix)
        rng = np.random.default_rng(BOOT_SEED+si)
        for start in range(0, repetitions, 256):
            stop = min(start+256, repetitions)
            weights = rng.multinomial(n, np.full(n, 1/n), size=stop-start).astype(float)
            results[si, start:stop] = (weights @ matrix).reshape(stop-start, 3, 6, 6)
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, counts=results, identity=identity)
    return results

def confidence(values):
    values = np.asarray(values)
    return np.nanpercentile(values, [2.5, 97.5], axis=0)

def holm(p_values):
    values = np.asarray(p_values, float)
    order = np.argsort(values)
    adjusted = np.maximum.accumulate(values[order] * (len(values)-np.arange(len(values))))
    out = np.empty_like(values); out[order] = np.minimum(adjusted, 1.)
    return out

def arguments(description, boot=True):
    import argparse
    p = argparse.ArgumentParser(description=description)
    if boot:
        p.add_argument('--boot', type=int, default=10000)
    return p

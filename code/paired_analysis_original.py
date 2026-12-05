#!/usr/bin/env python3
"""
Paired patient-aware analysis for PAD-UFES-20 model comparisons.

Reproduces the protocol described in Section 3.6 of the manuscript:
  - paired differences computed on the same images within each split
  - B = 10,000 patient-cluster bootstrap replicates per split
    (patients resampled with replacement, all their images retained,
     both models evaluated on the same resampled patients)
  - pooled estimate: resample within each split, average the difference
    across splits in every replicate, then take percentiles
  - two-sided paired permutation test exchanging the two models'
    predictions for all images of a patient
  - image-level bootstrap repeated as the clustering sensitivity check
  - fixed seeds: 314159 (bootstrap), 271828 (permutation)

Usage
-----
  python3 paired_analysis.py --spec models.json [--out table5_extended]

models.json:
  {"models": {"D":     {"42": "preds/D_42.csv", "123": "...", "2026": "..."},
              "D8":    {"42": "...", "123": "...", "2026": "..."},
              "D+M+A": {"42": "...", "123": "...", "2026": "..."}},
   "comparisons": [["D+M+A", "D"], ["D+M+A", "D8"], ["D8", "D"]]}

Each prediction CSV needs the columns written by the training pipeline:
  img_id, patient_id, y_true, y_pred   (prob_* columns are not required here)
Differences are reported as  first model minus second model.
"""
import argparse, csv, json, sys
import numpy as np

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
K = len(CLASSES)
MALIGNANT = {CLASSES.index(c) for c in ("BCC", "MEL", "SCC")}
B_BOOT, B_PERM = 10_000, 10_000
SEED_BOOT, SEED_PERM = 314159, 271828


# ----------------------------------------------------------------- loading
def load(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit(f"{path}: empty")
    need = {"img_id", "patient_id", "y_true", "y_pred"}
    missing = need - set(rows[0])
    if missing:
        sys.exit(f"{path}: missing column(s) {sorted(missing)}")
    img = np.array([r["img_id"] for r in rows])
    pat = np.array([r["patient_id"] for r in rows])
    yt = np.array([int(r["y_true"]) for r in rows], dtype=np.int64)
    yp = np.array([int(r["y_pred"]) for r in rows], dtype=np.int64)
    order = np.argsort(img, kind="stable")
    return img[order], pat[order], yt[order], yp[order]


def align(split, a_path, b_path):
    """Load two prediction files for one split and assert they describe the
    same images, patients and labels (the Section 3.7 reproducibility check)."""
    ia, pa, ta, ya = load(a_path)
    ib, pb, tb, yb = load(b_path)
    for name, x, y in (("img_id", ia, ib), ("patient_id", pa, pb), ("y_true", ta, tb)):
        if not np.array_equal(x, y):
            sys.exit(f"split {split}: {name} differs between\n  {a_path}\n  {b_path}")
    return ia, pa, ta, ya, yb


# ----------------------------------------------------------------- metrics
def confusion(yt, yp):
    return np.bincount(yt * K + yp, minlength=K * K).reshape(K, K)


def outcomes(yt, yp):
    """The six outcomes reported in Table 5, from one confusion matrix."""
    cm = confusion(yt, yp)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)      # true per class
    predicted = cm.sum(0).astype(float)    # predicted per class

    with np.errstate(divide="ignore", invalid="ignore"):
        sens = np.where(support > 0, tp / np.where(support > 0, support, 1), np.nan)
        prec = np.where(predicted > 0, tp / np.where(predicted > 0, predicted, 1), 0.0)
        f1 = np.where((prec + np.nan_to_num(sens)) > 0,
                      2 * prec * np.nan_to_num(sens) / np.where((prec + np.nan_to_num(sens)) > 0,
                                                                prec + np.nan_to_num(sens), 1),
                      0.0)

    macro_f1 = float(f1.mean())
    present = support > 0
    bacc = float(np.nanmean(sens[present])) if present.any() else np.nan
    acc = float(tp.sum() / cm.sum()) if cm.sum() else np.nan

    def class_sens(k):
        return float(tp[k] / support[k]) if support[k] > 0 else np.nan

    mal_rows = sorted(MALIGNANT)
    mal_total = cm[mal_rows, :].sum()
    mal_hit = cm[np.ix_(mal_rows, mal_rows)].sum()
    mal_sens = float(mal_hit / mal_total) if mal_total else np.nan

    return {
        "Macro-F1": macro_f1,
        "Balanced Accuracy": bacc,
        "Accuracy": acc,
        "SCC sensitivity": class_sens(CLASSES.index("SCC")),
        "MEL sensitivity": class_sens(CLASSES.index("MEL")),
        "Malignant sensitivity": mal_sens,
    }


OUTCOME_ORDER = ["Macro-F1", "Balanced Accuracy", "Accuracy",
                 "SCC sensitivity", "MEL sensitivity", "Malignant sensitivity"]


def diff(yt, ya, yb):
    oa, ob = outcomes(yt, ya), outcomes(yt, yb)
    return np.array([oa[k] - ob[k] for k in OUTCOME_ORDER], dtype=float)


# ----------------------------------------------------------------- resampling
def patient_index(pat):
    """(list of image-index arrays per patient, image -> patient index)."""
    uniq, inv = np.unique(pat, return_inverse=True)
    return [np.flatnonzero(inv == i) for i in range(len(uniq))], inv


def boot_replicates(splits, b, rng, cluster=True):
    """(b, n_outcomes) array of pooled differences, one row per replicate."""
    out = np.empty((b, len(OUTCOME_ORDER)), dtype=float)
    per_split = np.empty((len(splits), len(OUTCOME_ORDER)), dtype=float)
    with np.errstate(invalid="ignore"):
        import warnings
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        for r in range(b):
            for s, (pat, yt, ya, yb, groups, inv) in enumerate(splits):
                if cluster:
                    pick = rng.integers(0, len(groups), len(groups))
                    idx = np.concatenate([groups[i] for i in pick])
                else:
                    idx = rng.integers(0, len(yt), len(yt))
                per_split[s] = diff(yt[idx], ya[idx], yb[idx])
            out[r] = np.nanmean(per_split, axis=0)
    return out


def permutation_p(splits, b, rng, observed):
    """Two-sided paired permutation p for the primary outcome (Macro-F1),
    exchanging both models' predictions for all images of a patient."""
    i_primary = OUTCOME_ORDER.index("Macro-F1")
    count = 0
    per_split = np.empty(len(splits), dtype=float)
    for _ in range(b):
        for s, (pat, yt, ya, yb, groups, inv) in enumerate(splits):
            swap = (rng.random(len(groups)) < 0.5)[inv]   # patient draw -> image mask
            pa = np.where(swap, yb, ya)
            pb = np.where(swap, ya, yb)
            per_split[s] = diff(yt, pa, pb)[i_primary]
        if abs(float(np.nanmean(per_split))) >= abs(observed) - 1e-12:
            count += 1
    return (1 + count) / (b + 1)


# ----------------------------------------------------------------- reporting
def fmt(v, lo, hi, dp=3):
    if np.isnan(v):
        return "n/a"
    sign = "+" if v >= 0 else "−"
    return f"{sign}{abs(v):.{dp}f} ({lo:+.{dp}f}, {hi:+.{dp}f})".replace("+-", "−")


def run(models, a, b, seeds, n_boot, n_perm, quick):
    splits = []
    for s in seeds:
        if s not in models[a] or s not in models[b]:
            sys.exit(f"missing split {s} for {a} or {b}")
        img, pat, yt, ya, yb = align(s, models[a][s], models[b][s])
        groups, inv = patient_index(pat)
        splits.append((pat, yt, ya, yb, groups, inv))

    per_split_obs = np.array([diff(yt, ya, yb) for _, yt, ya, yb, _, _ in splits])
    pooled_obs = np.nanmean(per_split_obs, axis=0)

    rng = np.random.default_rng(SEED_BOOT)
    pooled_rep = boot_replicates(splits, n_boot, rng, cluster=True)
    pooled_lo, pooled_hi = np.nanpercentile(pooled_rep, [2.5, 97.5], axis=0)

    split_ci = []
    for s_i, sp in enumerate(splits):
        r = np.random.default_rng(SEED_BOOT + 1 + s_i)
        rep = boot_replicates([sp], n_boot, r, cluster=True)
        split_ci.append(np.nanpercentile(rep, [2.5, 97.5], axis=0))

    rng_img = np.random.default_rng(SEED_BOOT)
    img_rep = boot_replicates(splits, max(n_boot // 5, 200), rng_img, cluster=False)
    img_lo, img_hi = np.nanpercentile(img_rep, [2.5, 97.5], axis=0)

    p = None
    if not quick:
        p = permutation_p(splits, n_perm, np.random.default_rng(SEED_PERM),
                          pooled_obs[OUTCOME_ORDER.index("Macro-F1")])

    return dict(a=a, b=b, seeds=seeds, per_split_obs=per_split_obs, pooled_obs=pooled_obs,
                pooled_lo=pooled_lo, pooled_hi=pooled_hi, split_ci=split_ci,
                img_lo=img_lo, img_hi=img_hi, p=p)


def report(res):
    a, b, seeds = res["a"], res["b"], res["seeds"]
    print(f"\n=== {a} minus {b} ===")
    head = ["Outcome"] + [f"Seed {s}" for s in seeds] + ["Pooled"]
    print(" | ".join(head))
    rows = []
    for i, name in enumerate(OUTCOME_ORDER):
        cells = [name]
        for s_i in range(len(seeds)):
            cells.append(fmt(res["per_split_obs"][s_i][i],
                             res["split_ci"][s_i][0][i], res["split_ci"][s_i][1][i]))
        cells.append(fmt(res["pooled_obs"][i], res["pooled_lo"][i], res["pooled_hi"][i]))
        print(" | ".join(cells))
        rows.append(cells)
    print(f"image-level bootstrap, Macro-F1 pooled CI: "
          f"({res['img_lo'][0]:+.3f}, {res['img_hi'][0]:+.3f})  [clustering check]")
    if res["p"] is not None:
        print(f"paired permutation p (Macro-F1, two-sided): {res['p']:.4f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON file with models and comparisons")
    ap.add_argument("--out", default=None, help="write <out>.csv with every row")
    ap.add_argument("--boot", type=int, default=B_BOOT)
    ap.add_argument("--perm", type=int, default=B_PERM)
    ap.add_argument("--quick", action="store_true",
                    help="skip the permutation test (fast smoke run)")
    args = ap.parse_args()

    spec = json.load(open(args.spec, encoding="utf-8"))
    models = {m: {str(k): v for k, v in d.items()} for m, d in spec["models"].items()}
    seeds = [str(s) for s in spec.get("seeds", ["42", "123", "2026"])]

    all_rows = []
    for a, b in spec["comparisons"]:
        if a not in models or b not in models:
            print(f"skipping {a} vs {b}: predictions not available", file=sys.stderr)
            continue
        res = run(models, a, b, seeds, args.boot, args.perm, args.quick)
        for cells in report(res):
            all_rows.append([f"{a} minus {b}"] + cells)
        if res["p"] is not None:
            all_rows.append([f"{a} minus {b}", "permutation p (Macro-F1)",
                             "", "", "", f"{res['p']:.4f}"])

    if args.out:
        path = args.out if args.out.endswith(".csv") else args.out + ".csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Comparison", "Outcome"] + [f"Seed {s}" for s in seeds] + ["Pooled"])
            w.writerows(all_rows)
        print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()

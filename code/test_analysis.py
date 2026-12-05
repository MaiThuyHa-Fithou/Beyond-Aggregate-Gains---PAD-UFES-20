"""Numerical and integrity tests; no training or simulated research results."""
import tempfile
import unittest
from unittest.mock import patch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from analysis_common import *
import analysis_common
from operating_point import select_point
from verify_integrity import verify

class AnalysisTests(unittest.TestCase):
    def test_metrics_match_sklearn(self):
        y=np.array([0,0,0,1,1,2,2,2,3,4,5,5]);p=np.array([0,1,0,1,2,1,2,2,3,5,5,0])
        frame=pd.DataFrame({'y_true':y,'y_pred':p})
        cm=cm_for(frame,6);m=cm_metrics(cm)
        self.assertAlmostEqual(float(m['accuracy']),accuracy_score(y,p))
        self.assertAlmostEqual(float(m['balanced_accuracy']),balanced_accuracy_score(y,p))
        self.assertAlmostEqual(float(m['macro_f1']),f1_score(y,p,labels=range(6),average='macro',zero_division=0))
        precision,recall,f1,_=precision_recall_fscore_support(y,p,labels=range(6),zero_division=0)
        np.testing.assert_allclose(m['precision'],precision);np.testing.assert_allclose(m['recall'],recall)
        np.testing.assert_allclose(m['f1'],f1)
        for k in range(6):
            negatives=y!=k
            self.assertAlmostEqual(m['specificity'][k],np.mean(p[negatives]!=k))

    def test_fixed_class_macro_f1_and_undefined_recall(self):
        cm=np.array([[3,0,0],[0,2,0],[0,0,0]])
        m=cm_metrics(cm)
        self.assertAlmostEqual(float(m['macro_f1']),2/3)
        self.assertAlmostEqual(float(m['balanced_accuracy']),1.)
        self.assertTrue(np.isnan(m['recall'][2]))

    def test_group_counts_equal_explicit_patient_resampling(self):
        frame=pd.DataFrame({'patient_id':['a','a','b','c','c'], 'y_true':[0,1,1,0,1], 'y_pred':[0,0,1,1,1]})
        names,grouped=group_cms(frame,2)
        weights=np.array([2,0,1])
        explicit=frame.iloc[[0,1,0,1,3,4]]
        np.testing.assert_array_equal((weights@grouped).reshape(2,2),cm_for(explicit,2))

    def test_holm_known_values(self):
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])

    def test_operating_threshold_constraint_and_optimality(self):
        y=np.array([0,0,0,0,1,1,1,1]);score=np.array([.2,.3,.3,.6,.25,.5,.7,.9])
        for target in [.5,.75,1.]:
            result=select_point(y,score,target)
            self.assertGreaterEqual(result['specificity']+1e-12,target)
            best=0.
            for threshold in [np.inf,*np.unique(score)]:
                prediction=score>=threshold
                specificity=np.mean(~prediction[y==0]);sensitivity=np.mean(prediction[y==1])
                if specificity>=target:best=max(best,sensitivity)
            self.assertAlmostEqual(result['sensitivity'],best)

    def test_malignant_positive_sensitivity_not_balanced_accuracy(self):
        cm=np.array([[90,10],[40,60]])
        metrics=cm_metrics(cm)
        self.assertAlmostEqual(metrics['recall'][1],.6)
        self.assertAlmostEqual(metrics['specificity'][1],.9)
        self.assertAlmostEqual(float(metrics['balanced_accuracy']),.75)

    def test_canonical_data_integrity(self):
        report=verify()
        self.assertEqual(report['prediction_files'],15)
        self.assertTrue(all(r['six_model_sha256_equal'] for r in report['split_checks']))

    def test_argmax_mismatch_is_rejected(self):
        frame=load_predictions('D',42).copy()
        frame.loc[0,'y_pred']=(int(frame.loc[0,'y_pred'])+1)%6
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'changed.csv';frame.to_csv(path,index=False)
            with patch.object(analysis_common,'prediction_path',return_value=path):
                with self.assertRaisesRegex(ValueError,'argmax'):
                    load_predictions('D',42)

    def test_wrong_seed_is_rejected(self):
        frame=load_predictions('D',42).copy();frame['seed']=123
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'changed.csv';frame.to_csv(path,index=False)
            with patch.object(analysis_common,'prediction_path',return_value=path):
                with self.assertRaisesRegex(ValueError,'seed mismatch'):
                    load_predictions('D',42)

    def test_class_table_confusion_totals(self):
        table=pd.read_csv(ROOT/'results/tableA1_per_split_class.csv')
        self.assertEqual(len(table),54)
        np.testing.assert_allclose(table.tp+table.fn,table.support)
        np.testing.assert_allclose(table.tp+table.fn+table.fp+table.tn,460)
        np.testing.assert_allclose(table.groupby(['model','seed']).support.sum().to_numpy(),460)

if __name__=='__main__':unittest.main(verbosity=2)

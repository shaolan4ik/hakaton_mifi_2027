"""Check causal rule baseline and batching against the production normalizer."""
import unittest
import numpy as np

from src.features.normalizationCNN import SymbolNormalizer
from src.models.compare_models import cnn_batch
from src.models.notebook_rule import features, predict, fit_thresholds


class ComparisonChecks(unittest.TestCase):
    def values(self):
        close = 100 + np.arange(100) * .25
        return np.column_stack([close-.1, close+.5, close-.5, close, np.arange(100)*10.])

    def test_batch_normalization_equals_independent_windows_including_first_row_reset(self):
        values = self.values()
        normalizer = SymbolNormalizer(mode="relative_robust")
        normalizer.fit_train_symbol("CHECK", values, np.arange(100)*60000)
        ends = np.array([63, 70, 99])
        actual = cnn_batch(normalizer, "CHECK", values, ends)
        for i,end in enumerate(ends):
            expected = normalizer.transform_window("CHECK", values[end-63:end+1], int(end)*60000)
            np.testing.assert_array_equal(actual[i].T, expected)

    def test_notebook_rule_uses_only_past_closes(self):
        values=self.values()[:,3]
        before=features(values)[63].copy()
        values[64:]*=1000
        np.testing.assert_equal(features(values)[63],before)

    def test_original_rule_inclusive_thresholds_and_efficiency_gate(self):
        x=np.array([[.01,.5],[-.01,.5],[.02,.4],[0.,1.]])
        np.testing.assert_equal(predict(x,{'t_r10':.01,'t_er10':.5}),[1,-1,0,0])

    def test_original_quantiles_on_float32_training_features(self):
        thresholds=fit_thresholds([[.01,.1],[.02,.2],[.03,.3],[.04,.4]])
        self.assertAlmostEqual(thresholds['t_r10'],.0301,places=7)
        self.assertAlmostEqual(thresholds['t_er10'],.25,places=7)


if __name__ == "__main__": unittest.main()

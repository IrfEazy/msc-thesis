import unittest

import numpy

from MLC.functions import assess


class AssessTests(unittest.TestCase):
    def setUp(self):
        # Label 2 has a single true class.
        self.Y = numpy.array([[1, 0, 1], [0, 1, 1], [1, 1, 1], [0, 0, 1]])
        self.P = numpy.array([[1, 0, 0], [0, 1, 1], [1, 0, 1], [0, 1, 1]])
        self.S = numpy.array(
            [[0.9, 0.2, 0.4], [0.1, 0.8, 0.7], [0.7, 0.4, 0.9], [0.3, 0.6, 0.5]]
        )

    def test_single_class_label_auc_is_nan(self):
        report = assess(self.Y, self.P, self.S)["report"]
        self.assertTrue(numpy.isnan(report["2"]["auc"]))
        self.assertAlmostEqual(report["macro avg"]["auc"], 0.875)

    def test_scores_change_auc(self):
        report = assess(self.Y, self.P, self.S)["report"]
        self.assertAlmostEqual(report["0"]["auc"], 1.0)
        self.assertAlmostEqual(report["1"]["auc"], 0.75)

    def test_without_scores_auc_uses_predictions(self):
        r = assess(self.Y, self.P)
        self.assertAlmostEqual(r["report"]["0"]["auc"], 1.0)
        self.assertAlmostEqual(r["report"]["1"]["auc"], 0.5)
        self.assertAlmostEqual(r["accuracy"], 0.25)
        self.assertAlmostEqual(r["hamming_loss"], 0.25)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from clip_retrieval.metrics import compute_retrieval_metrics


class RetrievalMetricsTest(unittest.TestCase):
    def test_perfect_ranking(self) -> None:
        ranking = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]])
        metrics = compute_retrieval_metrics(ranking)

        self.assertEqual(metrics.correct_ranks, [1, 1, 1])
        self.assertEqual(metrics.recall_at_1, 1.0)
        self.assertEqual(metrics.mean_reciprocal_rank, 1.0)

    def test_mixed_ranking(self) -> None:
        ranking = np.array([[1, 0, 2], [2, 1, 0], [2, 1, 0]])
        metrics = compute_retrieval_metrics(ranking)

        self.assertEqual(metrics.correct_ranks, [2, 2, 1])
        self.assertAlmostEqual(metrics.recall_at_1, 1 / 3)
        self.assertEqual(metrics.recall_at_3, 1.0)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from clip_retrieval.metrics import compute_retrieval_metrics


class RetrievalMetricsTest(unittest.TestCase):
    def test_perfect_diagonal_ranking(self) -> None:
        similarity = np.eye(3)
        metrics = compute_retrieval_metrics(similarity, k_values=(1, 3))

        self.assertEqual(metrics.first_relevant_ranks, [1, 1, 1])
        self.assertEqual(metrics.recall[1], 1.0)
        self.assertEqual(metrics.recall[3], 1.0)
        self.assertEqual(metrics.median_rank, 1.0)
        self.assertEqual(metrics.mean_average_precision, 1.0)

    def test_mixed_diagonal_ranking(self) -> None:
        similarity = np.array(
            [
                [0.9, 1.0, 0.0],  # Correct candidate 0 lands at rank 2.
                [0.0, 0.8, 1.0],  # Correct candidate 1 lands at rank 2.
                [0.1, 0.2, 1.0],  # Correct candidate 2 lands at rank 1.
            ]
        )
        metrics = compute_retrieval_metrics(similarity, k_values=(1, 3))

        self.assertEqual(metrics.first_relevant_ranks, [2, 2, 1])
        self.assertAlmostEqual(metrics.recall[1], 1 / 3)
        self.assertEqual(metrics.recall[3], 1.0)
        self.assertEqual(metrics.median_rank, 2.0)
        self.assertAlmostEqual(metrics.mean_average_precision, 2 / 3)

    def test_multiple_relevant_candidates(self) -> None:
        # Flickr30K-style case: several captions describe the same image.
        similarity = np.array(
            [
                [0.9, 0.8, 0.1],
                [0.2, 0.7, 0.6],
            ]
        )
        relevance = np.array(
            [
                [True, True, False],
                [False, False, True],
            ]
        )
        metrics = compute_retrieval_metrics(similarity, relevance, k_values=(1, 2))

        self.assertEqual(metrics.first_relevant_ranks, [1, 2])
        self.assertEqual(metrics.recall[1], 0.5)
        self.assertEqual(metrics.recall[2], 1.0)
        self.assertEqual(metrics.median_rank, 1.5)
        self.assertAlmostEqual(metrics.mean_average_precision, 0.75)

    def test_non_square_similarity_requires_relevance(self) -> None:
        similarity = np.zeros((2, 3))
        with self.assertRaises(ValueError):
            compute_retrieval_metrics(similarity)

    def test_relevance_shape_mismatch_raises(self) -> None:
        similarity = np.zeros((2, 2))
        with self.assertRaises(ValueError):
            compute_retrieval_metrics(similarity, np.ones((2, 3), dtype=bool))

    def test_query_without_relevant_candidates_raises(self) -> None:
        similarity = np.zeros((2, 2))
        relevance = np.array([[True, False], [False, False]])
        with self.assertRaises(ValueError):
            compute_retrieval_metrics(similarity, relevance)

    def test_invalid_k_values_raise(self) -> None:
        with self.assertRaises(ValueError):
            compute_retrieval_metrics(np.eye(2), k_values=(0, 1))

    def test_as_dict_uses_recall_prefix(self) -> None:
        metrics = compute_retrieval_metrics(np.eye(2), k_values=(1, 5))
        payload = metrics.as_dict()

        self.assertEqual(payload["recall_at_1"], 1.0)
        self.assertEqual(payload["recall_at_5"], 1.0)
        self.assertIn("median_rank", payload)
        self.assertIn("map", payload)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import torch

from clip_retrieval.retrieval import compute_similarity, rank_retrieval


class RetrievalTest(unittest.TestCase):
    def test_similarity_shape_and_ranking(self) -> None:
        image_features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        text_features = torch.tensor([[0.9, 0.1], [0.1, 0.9]])

        similarity = compute_similarity(image_features, text_features)
        result = rank_retrieval(similarity)

        self.assertEqual(similarity.shape, (2, 2))
        np.testing.assert_array_equal(result.image_to_text_order[0], [0, 1])
        np.testing.assert_array_equal(result.text_to_image_order[1], [1, 0])

    def test_dimension_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_similarity(torch.zeros(2, 3), torch.zeros(2, 4))


if __name__ == "__main__":
    unittest.main()

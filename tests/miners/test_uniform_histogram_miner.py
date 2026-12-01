import unittest

import pytest
import torch
from torch.overrides import TorchFunctionMode

from pytorch_metric_learning.distances import LpDistance, SNRDistance
from pytorch_metric_learning.miners import UniformHistogramMiner
from pytorch_metric_learning.utils import indexing

from .. import TEST_DEVICE, TEST_DTYPES

HISTC_UNSUPPORTED_DTYPES = {torch.float16}


class TestUniformHistogramMiner(unittest.TestCase):
    @pytest.mark.mps
    def test_grouped_sampling_preserves_occupied_bins_on_mps(self):
        distances = torch.tensor([0, 1, 2], dtype=torch.float32, device="mps")
        positions = torch.arange(3, device="mps")
        first, second = UniformHistogramMiner(num_bins=3).uniformly_distributed_pairs(
            distances, positions, positions + 10, 2
        )
        torch.testing.assert_close(
            first, torch.tensor([0, 0, 1, 1, 2, 2], device="mps")
        )
        torch.testing.assert_close(second, first + 10)

    def test_sampling_uses_linear_candidate_storage(self):
        size, per_bin = 2000, 20
        distances = torch.arange(size, dtype=torch.float32, device=TEST_DEVICE)
        positions = torch.arange(size, device=TEST_DEVICE)
        anchors, others = positions * 3 + 7, positions * 5 + 11

        class TensorElementBudget(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                values = result if isinstance(result, tuple | list) else (result,)
                for value in values:
                    if isinstance(value, torch.Tensor):
                        assert value.numel() <= 4 * size
                return result

        with TensorElementBudget():
            selected_a, selected_b = (
                UniformHistogramMiner().uniformly_distributed_pairs(
                    distances, anchors, others, per_bin
                )
            )
        selected = (selected_a - 7) // 3
        torch.testing.assert_close(selected, (selected_b - 11) // 5)
        torch.testing.assert_close(
            torch.bincount(selected // 20, minlength=100),
            torch.full((100,), per_bin, dtype=torch.long, device=TEST_DEVICE),
        )

    def test_grouped_sampling_is_uniform_reproducible_and_with_replacement(self):
        distances = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2, 2], device=TEST_DEVICE)
        anchors = torch.arange(len(distances), device=TEST_DEVICE)
        others = anchors + 100
        miner = UniformHistogramMiner(num_bins=3)
        torch.manual_seed(152)
        selected_a, selected_b = miner.uniformly_distributed_pairs(
            distances.float(), anchors, others, 6000
        )
        torch.manual_seed(152)
        repeated = miner.uniformly_distributed_pairs(
            distances.float(), anchors, others, 6000
        )
        torch.testing.assert_close(selected_a, repeated[0])
        torch.testing.assert_close(selected_b, repeated[1])
        torch.testing.assert_close(selected_a + 100, selected_b)
        torch.testing.assert_close(
            torch.bincount(distances[selected_a], minlength=3),
            torch.full((3,), 6000, dtype=torch.long, device=TEST_DEVICE),
        )
        counts = torch.bincount(selected_a, minlength=len(distances))
        expected = torch.tensor(
            [3000, 3000, 1500, 1500, 1500, 1500, 2000, 2000, 2000],
            device=TEST_DEVICE,
        )
        self.assertTrue(torch.all((counts - expected).abs() < expected * 0.2))

    def test_uniform_histogram_miner(self):
        torch.manual_seed(93612)
        batch_size = 128
        embedding_size = 32
        num_bins, pos_per_bin, neg_per_bin = 100, 25, 123
        for distance in [
            LpDistance(p=1),
            LpDistance(p=2),
            LpDistance(normalize_embeddings=False),
            SNRDistance(),
        ]:
            miner = UniformHistogramMiner(
                num_bins=num_bins,
                pos_per_bin=pos_per_bin,
                neg_per_bin=neg_per_bin,
                distance=distance,
            )
            for dtype in TEST_DTYPES:
                embeddings = torch.randn(
                    batch_size, embedding_size, device=TEST_DEVICE, dtype=dtype
                )
                labels = torch.randint(0, 2, size=(batch_size,), device=TEST_DEVICE)

                a1, p, a2, n = indexing.get_all_pairs_indices(labels)
                dist_mat = distance(embeddings)
                pos_pairs = dist_mat[a1, p]
                neg_pairs = dist_mat[a2, n]

                a1, p, a2, n = miner(embeddings, labels)

                if dtype in HISTC_UNSUPPORTED_DTYPES:
                    continue

                pos_histogram = torch.histc(
                    dist_mat[a1, p],
                    bins=num_bins,
                    min=torch.min(pos_pairs).item(),
                    max=torch.max(pos_pairs).item(),
                )
                neg_histogram = torch.histc(
                    dist_mat[a2, n],
                    bins=num_bins,
                    min=torch.min(neg_pairs).item(),
                    max=torch.max(neg_pairs).item(),
                )

                self.assertTrue(
                    torch.all((pos_histogram == pos_per_bin) | (pos_histogram == 0))
                )
                self.assertTrue(
                    torch.all((neg_histogram == neg_per_bin) | (neg_histogram == 0))
                )

    def test_no_positives(self):
        miner = UniformHistogramMiner()
        batch_size = 32
        for dtype in TEST_DTYPES:
            embeddings = torch.randn(batch_size, 64).type(dtype).to(TEST_DEVICE)
            labels = torch.arange(batch_size).to(TEST_DEVICE)
            a1, p, _, _ = miner(embeddings, labels)
            self.assertTrue(len(a1) == len(p) == 0)

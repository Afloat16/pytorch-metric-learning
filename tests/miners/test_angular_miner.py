import math
import unittest

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode

from pytorch_metric_learning.distances import LpDistance
from pytorch_metric_learning.miners import AngularMiner
from pytorch_metric_learning.types import PairIndices, TripletIndices

from .. import TEST_DEVICE, TEST_DTYPES, helpers


def anchor_positive_negative_triplets(labels):
    num_points = len(labels)
    for i in range(num_points):
        for j in range(num_points):
            if j == i or labels[j] != labels[i]:
                continue
            for k in range(num_points):
                if k not in (i, j) and labels[k] != labels[j]:
                    yield i, j, k


def triplet_angles(embeddings, labels):
    embeddings = torch.nn.functional.normalize(embeddings.detach().double(), dim=1)
    angles = []
    for i, j, k in anchor_positive_negative_triplets(labels):
        anchor, positive, negative = embeddings[i], embeddings[j], embeddings[k]
        center = (anchor + positive) / 2
        ap_dist = torch.linalg.vector_norm(anchor - positive)
        nc_dist = torch.linalg.vector_norm(center - negative)
        angles.append((i, j, k, torch.atan(ap_dist / (2 * nc_dist))))
    return angles


class TestAngularMiner(unittest.TestCase):
    def test_angular_miner(self):
        for dtype in TEST_DTYPES:
            embeddings = helpers.planar_embeddings(range(16), dtype)
            labels = torch.randint(low=0, high=2, size=(16,)).to(TEST_DEVICE)
            angles = triplet_angles(embeddings, labels)

            for angle_in_degrees in range(0, 70, 10):
                miner = AngularMiner(angle_in_degrees)
                angle_in_radians = np.radians(angle_in_degrees)
                correct_triplets = {
                    (i, j, k) for i, j, k, angle in angles if angle > angle_in_radians
                }
                a1, p1, n1 = miner(embeddings, labels)
                mined_triplets = {
                    (a.item(), p.item(), n.item())
                    for a, p, n in zip(a1, p1, n1, strict=True)
                }
                self.assertTrue(mined_triplets == correct_triplets)

    def test_empty_output(self):
        for dtype in TEST_DTYPES:
            miner = AngularMiner(35)
            batch_size = 32
            embeddings = torch.randn(batch_size, 64).to(TEST_DEVICE).type(dtype)
            labels = torch.arange(batch_size).to(TEST_DEVICE)
            a, p, n = miner(embeddings, labels)
            self.assertTrue(len(a) == 0)
            self.assertTrue(len(p) == 0)
            self.assertTrue(len(n) == 0)


def angular_reference(embeddings, reference, candidates, alpha):
    eps = max(1e-12, torch.finfo(embeddings.dtype).tiny)

    def normalized(tensor):
        result = []
        for row in tensor.detach().double().tolist():
            norm = max(math.sqrt(math.fsum(x * x for x in row)), eps)
            result.append([x / norm for x in row])
        return result

    queries, references = normalized(embeddings), normalized(reference)
    kept = []
    for a, p, n in candidates:
        anchor, positive, negative = queries[a], references[p], references[n]
        ap = math.sqrt(
            math.fsum((x - y) ** 2 for x, y in zip(anchor, positive, strict=True))
        )
        nc = math.sqrt(
            math.fsum(
                (z - (x + y) / 2) ** 2
                for x, y, z in zip(anchor, positive, negative, strict=True)
            )
        )
        angle = math.atan(ap / (2 * nc)) if nc else math.pi / 2 if ap else math.nan
        if angle > math.radians(alpha):
            kept.append((a, p, n))
    return kept


def triplet_rows(indices):
    return list(zip(*(x.tolist() for x in indices), strict=True))


def axis_embeddings(dtype):
    return torch.tensor(
        [[3, 0, 0], [0, 2, 0], [-4, 0, 0], [0, -5, 0], [0, 0, 6], [0, 0, -7]],
        device=TEST_DEVICE,
        dtype=dtype,
    )


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("separate_reference", [False, True])
@pytest.mark.parametrize("repeat", [1, 1300])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_candidate_order_and_repetitions_match_scalar_geometry(
    dtype, separate_reference, repeat, index_dtype
):
    embeddings = axis_embeddings(dtype)
    labels = torch.tensor([-2, -2, 3, 3, 7, 7], device=TEST_DEVICE)
    reference = embeddings * 2 if separate_reference else embeddings
    supplied = [
        (5, 4, 0),
        (0, 1, 3),
        (2, 3, 0),
        (5, 4, 0),
        (1, 0, 2),
        (3, 2, 4),
        (4, 5, 1),
    ]
    candidates = TripletIndices(
        *torch.tensor(supplied * repeat, device=TEST_DEVICE, dtype=index_dtype).T
    )
    expected = angular_reference(embeddings, reference, supplied, 35) * repeat
    actual = AngularMiner(35)(
        embeddings,
        labels,
        candidates,
        ref_emb=reference if separate_reference else None,
        ref_labels=labels if separate_reference else None,
    )
    assert triplet_rows(actual) == expected
    assert all(x.dtype == index_dtype for x in actual)
    assert all(x.device == embeddings.device for x in actual)


@pytest.mark.parametrize("dtype", TEST_DTYPES)
def test_supplied_pairs_keep_grouped_triplet_order(dtype):
    embeddings = axis_embeddings(dtype)
    labels = torch.tensor([-2, -2, 3, 3, 7, 7], device=TEST_DEVICE)
    positive = [(4, 5), (0, 1), (4, 5), (2, 3)]
    negative = [(0, 3), (4, 0), (2, 1), (4, 2), (0, 4)]
    candidates = PairIndices(
        *torch.tensor(positive, device=TEST_DEVICE).T,
        *torch.tensor(negative, device=TEST_DEVICE).T,
    )
    triplets = [(a, p, n) for a, p in positive for b, n in negative if a == b]
    expected = angular_reference(embeddings, embeddings, triplets, 35)
    assert triplet_rows(AngularMiner(35)(embeddings, labels, candidates)) == expected


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("alpha", [0, 20, 45, 90])
def test_degenerate_and_boundary_angles_retain_strict_threshold(dtype, alpha):
    embeddings = torch.tensor(
        [[1, 0], [-1, 0], [0, 1], [0, 0], [1e-7, 0], [0, 1e-7]],
        dtype=dtype,
        device=TEST_DEVICE,
    )
    labels = torch.tensor([0, 0, 1, 1, 2, 2], device=TEST_DEVICE)
    supplied = [(0, 1, 2), (0, 1, 3), (0, 0, 1), (0, 0, 0), (3, 3, 3), (4, 5, 2)]
    candidates = TripletIndices(*torch.tensor(supplied, device=TEST_DEVICE).T)
    expected = angular_reference(embeddings, embeddings, supplied, alpha)
    assert triplet_rows(AngularMiner(alpha)(embeddings, labels, candidates)) == expected


def test_large_candidate_set_bounds_feature_intermediates():
    generator = torch.Generator().manual_seed(17)
    embeddings = torch.randn(128, 32, generator=generator).to(TEST_DEVICE)
    labels = torch.arange(128, device=TEST_DEVICE) // 4
    largest = 0

    class FeatureBudget(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            nonlocal largest
            result = func(*args, **(kwargs or {}))
            values = result if isinstance(result, tuple | list) else (result,)
            for value in values:
                if (
                    isinstance(value, torch.Tensor)
                    and value.is_floating_point()
                    and value.ndim == 2
                    and value.shape[1] == embeddings.shape[1]
                ):
                    largest = max(largest, value.numel())
            return result

    with FeatureBudget():
        actual = AngularMiner(0)(embeddings, labels)
    assert largest <= 128 * len(embeddings) * embeddings.shape[1]
    expected = list(anchor_positive_negative_triplets(labels.cpu().tolist()))
    assert triplet_rows(actual) == expected


def test_sparse_candidates_do_not_normalize_unused_input_rows():
    class NormalizationBudget(LpDistance):
        def __init__(self):
            super().__init__()
            self.rows = 0

        def normalize(self, embeddings, dim=1):
            self.rows += len(embeddings)
            return super().normalize(embeddings, dim)

    embeddings = axis_embeddings(torch.float32).repeat(1000, 1)
    labels = torch.arange(len(embeddings), device=TEST_DEVICE) // 2
    supplied = [(5999, 5998, 0), (0, 1, 5997), (3002, 3003, 100)]
    candidates = TripletIndices(*torch.tensor(supplied, device=TEST_DEVICE).T)
    distance = NormalizationBudget()
    expected = angular_reference(embeddings, embeddings, supplied, 35)
    actual = AngularMiner(35, distance=distance)(embeddings, labels, candidates)
    assert distance.rows <= 3 * len(supplied)
    assert triplet_rows(actual) == expected


@pytest.mark.parametrize("supplied", [[], [(5, 4, 0)], [(0, 1, 3)]])
@pytest.mark.parametrize("separate_reference", [False, True])
def test_empty_and_single_candidates(supplied, separate_reference):
    embeddings = axis_embeddings(torch.float32)
    labels = torch.tensor([-2, -2, 3, 3, 7, 7], device=TEST_DEVICE)
    reference = embeddings * 2 if separate_reference else embeddings
    candidates = TripletIndices(
        *torch.tensor(supplied, dtype=torch.long, device=TEST_DEVICE).reshape(-1, 3).T
    )
    expected = angular_reference(embeddings, reference, supplied, 35)
    actual = AngularMiner(35)(
        embeddings,
        labels,
        candidates,
        ref_emb=reference if separate_reference else None,
        ref_labels=labels if separate_reference else None,
    )
    assert triplet_rows(actual) == expected

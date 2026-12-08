from itertools import product
from unittest.mock import patch

import pytest
import torch

from pytorch_metric_learning.losses import HistogramLoss
from pytorch_metric_learning.types import PairIndices, TripletIndices

from .. import TEST_DEVICE, TEST_DTYPES, helpers


def enumerated_pairs(labels=None, indices=None):
    if indices is None:
        assert labels is not None
        triplets = [
            (a, p, n)
            for a, p, n in product(range(len(labels)), repeat=3)
            if a != p and labels[a] == labels[p] and labels[a] != labels[n]
        ]
    elif isinstance(indices, PairIndices):
        a1, positives, a2, negatives = [x.tolist() for x in indices]
        triplets = [
            (a, p, n)
            for a, p in zip(a1, positives, strict=True)
            for other_a, n in zip(a2, negatives, strict=True)
            if a == other_a
        ]
    else:
        triplets = list(zip(*(x.tolist() for x in indices), strict=True))
    return (
        sorted({tuple(sorted((a, p))) for a, p, _ in triplets}),
        sorted({tuple(sorted((a, n))) for a, _, n in triplets}),
    )


def reference_loss(matrix, pairs, num_bins):
    if not pairs[0]:
        return matrix.sum() * 0
    nodes = torch.linspace(-1, 1, num_bins + 1, dtype=matrix.dtype)
    densities = []
    for selected in pairs:
        values = torch.stack([matrix[a, b] for a, b in selected]).clamp(-1, 1)
        weights = (1 - (values[:, None] - nodes).abs() * num_bins / 2).clamp_min(0)
        densities.append(weights.mean(dim=0))
    return (densities[1] * densities[0].cumsum(0)).sum()


def label_partitions(size):
    for labels in product(range(size), repeat=size):
        if labels[0] == 0 and all(
            labels[i] <= 1 + max(labels[:i]) for i in range(1, size)
        ):
            yield labels


@pytest.mark.parametrize("dtype", TEST_DTYPES)
def test_every_five_example_label_partition_matches_enumerated_triplets(dtype):
    source = torch.tensor(
        [
            [0.2, 0.7, -0.4],
            [0.9, 0.1, 0.3],
            [-0.6, 0.5, 0.8],
            [0.4, -0.8, 0.2],
            [-0.7, -0.3, 0.6],
        ]
    )
    for labels in label_partitions(5):
        embeddings = source.to(TEST_DEVICE, dtype).requires_grad_()
        exact = embeddings.detach().cpu().double().requires_grad_()
        normalized = torch.nn.functional.normalize(exact, dim=1)
        pairs = enumerated_pairs(labels)
        expected = reference_loss(normalized @ normalized.T, pairs, 5)
        actual = HistogramLoss(num_bins=5)(
            embeddings, torch.tensor(labels, device=TEST_DEVICE)
        )
        actual_gradient = torch.autograd.grad(actual, embeddings)[0]
        expected_gradient = torch.autograd.grad(expected, exact)[0]
        helpers.assert_close(actual.detach().cpu(), expected.detach(), dtype)
        helpers.assert_close(actual_gradient.cpu(), expected_gradient, dtype)


CANDIDATES = [
    (PairIndices, ([0, 0, 0, 1, 2, 2], [1, 1, 2, 0, 3, 3], [0, 0, 2, 4], [3, 4, 0, 1])),
    (PairIndices, ([-1, 1], [0, 2], [5, 1], [3, 4])),
    (PairIndices, ([-1, 1, -1], [0, 2, 0], [-1, 1], [-2, 4])),
    (PairIndices, ([0, 1], [1, 0], [], [])),
    (PairIndices, ([], [], [0, 1], [2, 3])),
    (PairIndices, ([0], [1], [2], [3])),
    (TripletIndices, ([0, 0, 0, 2, 2], [1, 1, 2, 3, 3], [3, 3, 4, 0, 1])),
    (TripletIndices, ([], [], [])),
]


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("kind,values", CANDIDATES)
@pytest.mark.parametrize("with_labels", [False, True])
def test_supplied_indices_preserve_pair_order_values_and_matrix_gradients(
    dtype, index_dtype, kind, values, with_labels
):
    indices = kind(
        *(torch.tensor(x, dtype=index_dtype, device=TEST_DEVICE) for x in values)
    )
    matrix = (
        torch.linspace(-0.83, 0.89, 36)
        .reshape(6, 6)
        .to(TEST_DEVICE, dtype)
        .requires_grad_()
    )
    exact = matrix.detach().cpu().double().requires_grad_()
    embeddings = torch.zeros(6, 2, dtype=dtype, device=TEST_DEVICE, requires_grad=True)
    labels = (
        torch.zeros(6, dtype=torch.long, device=TEST_DEVICE) if with_labels else None
    )
    pairs = enumerated_pairs(indices=indices)
    loss_fn = HistogramLoss(num_bins=5)
    with patch.object(
        loss_fn, "compute_density", wraps=loss_fn.compute_density
    ) as density:
        actual = loss_fn(embeddings, labels, indices, mat=matrix)
    expected = reference_loss(exact, pairs, 5)
    helpers.assert_close(actual.detach().cpu(), expected.detach(), dtype)
    if pairs[0]:
        assert density.call_count == 2
        for call, selected in zip(density.call_args_list, pairs, strict=True):
            wanted = torch.stack([matrix[a, b] for a, b in selected])
            torch.testing.assert_close(call.args[0], wanted, rtol=0, atol=0)
        actual_gradient = torch.autograd.grad(actual, matrix)[0]
        expected_gradient = torch.autograd.grad(expected, exact)[0]
        helpers.assert_close(actual_gradient.cpu(), expected_gradient, dtype)
    else:
        assert density.call_count == 0
        gradient = torch.autograd.grad(actual, embeddings)[0]
        assert torch.equal(gradient, torch.zeros_like(gradient))


def test_pair_histograms_keep_operator_allocations_quadratic_in_batch_size():
    size = 64
    embeddings = torch.randn(size, 8, requires_grad=True)
    labels = torch.arange(size) // (size // 2)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as trace:
        value = HistogramLoss()(embeddings, labels)
        value.backward()
    largest_allocation = max(event.cpu_memory_usage for event in trace.events())
    assert torch.isfinite(value)
    assert embeddings.grad is not None and torch.isfinite(embeddings.grad).all()
    assert largest_allocation <= 64 * size * size

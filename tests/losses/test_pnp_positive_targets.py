from itertools import product

import pytest
import torch

from pytorch_metric_learning.losses import PNPLoss

from .. import TEST_DEVICE, TEST_DTYPES, helpers


def reference_loss(matrix, labels, variant):
    anchor_values = []
    for anchor, label in enumerate(labels):
        positives = [other for other, value in enumerate(labels) if value == label]
        if len(positives) < 2:
            continue
        negatives = [other for other, value in enumerate(labels) if value != label]
        positive_values = []
        for positive in positives:
            rank = sum(
                (
                    torch.sigmoid(
                        (matrix[anchor, negative] - matrix[anchor, positive]) / 0.3
                    )
                    for negative in negatives
                ),
                start=matrix.sum() * 0,
            )
            if variant == "Ds":
                value = torch.log1p(rank)
            elif variant == "Dq":
                value = 1 - (1 + rank).pow(-3)
            elif variant == "Iu":
                value = (1 + rank) * torch.log1p(rank)
            elif variant == "Ib":
                value = (2 * rank - torch.log1p(2 * rank)) / 4
            else:
                value = rank
            positive_values.append(value)
        anchor_values.append(torch.stack(positive_values).mean())
    if not anchor_values:
        return matrix.sum() * 0
    return torch.stack(anchor_values).mean()


def label_partitions(size):
    for labels in product(range(size), repeat=size):
        if labels[0] == 0 and all(
            labels[i] <= 1 + max(labels[:i]) for i in range(1, size)
        ):
            yield labels


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("variant", ["Ds", "Dq", "Iu", "Ib", "O"])
def test_all_five_example_label_partitions_match_scalar_positive_ranks(dtype, variant):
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
        expected = reference_loss(normalized @ normalized.T, labels, variant)
        actual = PNPLoss(variant=variant, alpha=3, anneal=0.3)(
            embeddings, torch.tensor(labels, device=TEST_DEVICE)
        )
        actual_gradient = torch.autograd.grad(actual, embeddings)[0]
        expected_gradient = torch.autograd.grad(expected, exact)[0]
        assert actual.dtype == dtype
        helpers.assert_close(actual.detach().cpu(), expected.detach(), dtype)
        helpers.assert_close(actual_gradient.cpu(), expected_gradient, dtype)


@pytest.mark.parametrize(
    "dtype,embedding_dtype",
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
        (torch.float64, torch.float16),
        (torch.float32, torch.float64),
        (torch.float16, torch.float64),
    ],
)
@pytest.mark.parametrize("variant", ["Ds", "Dq", "Iu", "Ib", "O"])
def test_unbalanced_noncontiguous_matrix_keeps_positive_targets_and_gradients(
    dtype, embedding_dtype, variant
):
    matrix = (
        torch.linspace(-0.9, 0.9, 98)
        .reshape(7, 14)
        .to(TEST_DEVICE, dtype)[:, ::2]
        .requires_grad_()
    )
    assert not matrix.is_contiguous()
    labels = [4, 3, 4, 9, 3, 4, 10]
    exact = matrix.detach().cpu().double().requires_grad_()
    expected = reference_loss(exact, labels, variant)
    actual = PNPLoss(variant=variant, alpha=3, anneal=0.3)(
        torch.zeros(7, 2, dtype=embedding_dtype, device=TEST_DEVICE),
        torch.tensor(labels, device=TEST_DEVICE),
        mat=matrix,
    )
    actual_gradient = torch.autograd.grad(actual, matrix)[0]
    expected_gradient = torch.autograd.grad(expected, exact)[0]
    assert actual.dtype == torch.promote_types(dtype, embedding_dtype)
    helpers.assert_close(actual.detach().cpu(), expected.detach(), dtype)
    helpers.assert_close(actual_gradient.cpu(), expected_gradient, dtype)
    assert torch.equal(
        actual_gradient[[3, 6]], torch.zeros_like(actual_gradient[[3, 6]])
    )
    assert actual_gradient[:, [3, 6]].abs().max() > 0


def test_four_examples_per_class_keeps_operator_allocations_quadratic():
    size = 64
    embeddings = torch.randn(size, 8, requires_grad=True)
    labels = torch.arange(size) // 4
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as trace:
        value = PNPLoss()(embeddings, labels)
        value.backward()
    largest_allocation = max(event.cpu_memory_usage for event in trace.events())
    assert torch.isfinite(value)
    assert embeddings.grad is not None and torch.isfinite(embeddings.grad).all()
    assert largest_allocation <= 64 * size * size

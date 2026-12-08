import itertools

import pytest
import torch

from pytorch_metric_learning.distances import CosineSimilarity, LpDistance
from pytorch_metric_learning.losses import ContrastiveLoss
from pytorch_metric_learning.miners import MultiSimilarityMiner

from .. import TEST_DEVICE


def candidate_sets(labels, reference_labels, indices):
    if indices is None:
        candidates = itertools.product(range(len(labels)), range(len(reference_labels)))
        positive, negative = set(), set()
        for a, b in candidates:
            (positive if labels[a] == reference_labels[b] else negative).add((a, b))
    elif len(indices) == 3:
        anchors, positives, negatives = indices
        positive = set(zip(anchors, positives, strict=True))
        negative = set(zip(anchors, negatives, strict=True))
    else:
        a1, positives, a2, negatives = indices
        positive = set(zip(a1, positives, strict=True))
        negative = set(zip(a2, negatives, strict=True))
    return positive, negative


def enumerate_hard_pairs(matrix, candidates, epsilon, inverted):
    selected_positive, selected_negative = set(), set()
    for (a, p), (b, n) in itertools.product(*candidates):
        if a != b:
            continue
        positive, negative = matrix[a][p], matrix[a][n]
        if (
            (positive - epsilon < negative)
            if inverted
            else (positive + epsilon > negative)
        ):
            selected_positive.add((a, p))
        if (
            (negative + epsilon > positive)
            if inverted
            else (negative - epsilon < positive)
        ):
            selected_negative.add((a, n))
    return selected_positive, selected_negative


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize(
    "indices",
    [
        None,
        ([0, 0, 1, 2], [0, 0, 2, 3], [0, 0, 1, 3], [2, 3, 4, 0]),
        ([0, 0, 1, 2], [0, 1, 2, 3], [2, 2, 4, 0]),
        ([0, 1], [0, 2], [2, 3], [0, 1]),
        ([0], [0], [], []),
        ([], [], [0], [2]),
        ([], [], [], []),
        ([], [], []),
    ],
)
def test_candidate_sets_match_triplet_inequalities(dtype, inverted, indices):
    labels = [0, 1, 2, 3]
    reference_labels = [0, 0, 1, 2, 4]
    matrix = torch.tensor(
        [
            [0.5, 0.75, 0.25, 0.5, -0.75],
            [-0.25, 0.75, 0.5, 0.5, 0.25],
            [0.25, 0.5, 0.75, 0.0, -0.5],
            [-0.75, 0.25, 0.25, 0.0, 0.5],
        ],
        dtype=dtype,
        device=TEST_DEVICE,
    )
    if not inverted:
        matrix = 1 - matrix
    candidates = candidate_sets(labels, reference_labels, indices)
    expected = enumerate_hard_pairs(matrix.tolist(), candidates, 0.25, inverted)
    distance = (
        CosineSimilarity() if inverted else LpDistance(normalize_embeddings=False)
    )
    query = torch.zeros(len(labels), 2, dtype=dtype, device=TEST_DEVICE)
    reference = torch.zeros(len(reference_labels), 2, dtype=dtype, device=TEST_DEVICE)
    tuples = (
        None
        if indices is None
        else tuple(
            torch.tensor(values, dtype=torch.long, device=TEST_DEVICE)
            for values in indices
        )
    )
    actual = MultiSimilarityMiner(epsilon=0.25, distance=distance)(
        query,
        torch.tensor(labels, device=TEST_DEVICE),
        tuples,
        reference,
        torch.tensor(reference_labels, device=TEST_DEVICE),
        mat=matrix,
    )
    actual_sets = (
        set(zip(actual.pos_anchors.tolist(), actual.positives.tolist(), strict=True)),
        set(zip(actual.neg_anchors.tolist(), actual.negatives.tolist(), strict=True)),
    )
    assert actual_sets == expected
    assert all(
        len(values) == len(pairs)
        for values, pairs in zip(
            (actual.pos_anchors, actual.neg_anchors), expected, strict=True
        )
    )


def test_mined_pairs_preserve_downstream_loss_and_gradients():
    embeddings = torch.randn(12, 7, device=TEST_DEVICE, requires_grad=True)
    labels = torch.arange(12, device=TEST_DEVICE) // 3
    similarity = CosineSimilarity()(embeddings)
    candidates = candidate_sets(labels.tolist(), labels.tolist(), None)
    candidates = ({pair for pair in candidates[0] if pair[0] != pair[1]}, candidates[1])
    expected_pairs = enumerate_hard_pairs(similarity.tolist(), candidates, 0.125, True)
    reference_indices = tuple(
        torch.tensor(values, dtype=torch.long, device=TEST_DEVICE)
        for pairs in expected_pairs
        for values in zip(*sorted(pairs), strict=True)
    )
    mined = MultiSimilarityMiner(epsilon=0.125)(embeddings, labels, mat=similarity)
    loss_fn = ContrastiveLoss(
        pos_margin=0.75, neg_margin=0.25, distance=CosineSimilarity()
    )
    actual = loss_fn(embeddings, labels, mined, mat=similarity)
    expected = loss_fn(embeddings, labels, reference_indices, mat=similarity)
    torch.testing.assert_close(actual, expected)
    actual_gradient = torch.autograd.grad(actual, embeddings, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, embeddings)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)

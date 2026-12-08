from functools import partial

import pytest
import torch

from pytorch_metric_learning.distances import DotProductSimilarity, LpDistance
from pytorch_metric_learning.losses import NPairsLoss
from pytorch_metric_learning.types import PairIndices, TripletIndices
from pytorch_metric_learning.utils import indexing

from .. import TEST_DEVICE, TEST_DTYPES, helpers


def first_class_pairs(labels, candidates=None):
    pairs = {}
    if candidates is None:
        candidates = (
            (a, p)
            for a, label in enumerate(labels)
            for p, other in enumerate(labels)
            if a != p and label == other
        )
    for a, p in candidates:
        pairs.setdefault(labels[a], (a, p))
    values = [pairs[label] for label in sorted(pairs)]
    return tuple(zip(*values, strict=True)) if values else ((), ())


@pytest.mark.parametrize(
    "values",
    [[], [7], [9, -1, 4], [3] * 8, [8, 3, 8, -4, 3, 5, 8, -4, 99, 3, 5, 5, 101]],
)
def test_label_pairs_match_first_pair_for_each_class(values):
    labels = torch.tensor(values, dtype=torch.long, device=TEST_DEVICE)
    actual = indexing._convert_to_pos_pairs_with_unique_labels(None, labels)
    expected = first_class_pairs(values)
    for indices, reference in zip(actual, expected, strict=True):
        assert indices.tolist() == list(reference)
        assert indices.device == labels.device
        assert indices.dtype == torch.long


@pytest.mark.parametrize("triplets", [False, True])
def test_supplied_candidates_keep_first_occurrence_and_class_order(triplets):
    values = [8, 3, 8, -4, 3, 5, 8, -4, 99, 3, 5, 5, 101]
    labels = torch.tensor(values, device=TEST_DEVICE)
    a, p, n = (
        torch.tensor(x, device=TEST_DEVICE)
        for x in ([6, 9, 2, 11, 4], [2, 4, 0, 5, 1], [1, 0, 5, 4, 3])
    )
    candidates = TripletIndices(a, p, n) if triplets else PairIndices(a, p, a, n)
    actual = indexing._convert_to_pos_pairs_with_unique_labels(candidates, labels)
    expected = first_class_pairs(values, zip(a.tolist(), p.tolist(), strict=True))
    for indices, reference in zip(actual, expected, strict=True):
        assert indices.tolist() == list(reference)


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("distance_kind", ["similarity", "distance"])
@pytest.mark.parametrize("supplied", [False, True])
def test_loss_and_gradients_match_first_class_pair_objective(
    dtype, distance_kind, supplied
):
    values = [8, 3, 8, -4, 3, 5, 8, -4, 99, 3, 5, 5, 101]
    labels = torch.tensor(values, device=TEST_DEVICE)
    candidates = None
    reference_candidates = None
    if supplied:
        a, p, n = (
            torch.tensor(x, device=TEST_DEVICE)
            for x in ([6, 9, 2, 11, 4], [2, 4, 0, 5, 1], [1, 0, 5, 4, 3])
        )
        candidates = PairIndices(a, p, a, n)
        reference_candidates = zip(a.tolist(), p.tolist(), strict=True)
    anchors, positives = first_class_pairs(values, reference_candidates)
    distance = (
        DotProductSimilarity(normalize_embeddings=True)
        if distance_kind == "similarity"
        else LpDistance(normalize_embeddings=False)
    )
    loss = NPairsLoss(distance=distance)

    def reference(embeddings):
        if distance_kind == "similarity":
            normalized = torch.nn.functional.normalize(embeddings, dim=1)
            scores = normalized[list(anchors)] @ normalized[list(positives)].T
        else:
            delta = embeddings[list(anchors), None] - embeddings[list(positives)]
            scores = -torch.linalg.vector_norm(delta, dim=2)
        return (torch.logsumexp(scores, dim=1) - scores.diagonal()).mean()

    helpers.assert_matches_float64(
        partial(loss, labels=labels, indices_tuple=candidates),
        reference,
        [torch.randn(len(labels), 7)],
        dtype,
    )


@pytest.mark.parametrize("supplied", [False, True])
def test_missing_pairs_produce_differentiable_zero(supplied):
    embeddings = torch.randn(5, 3, device=TEST_DEVICE, requires_grad=True)
    labels = (
        torch.arange(5, device=TEST_DEVICE)
        if not supplied
        else torch.zeros(5, device=TEST_DEVICE, dtype=torch.long)
    )
    empty = torch.empty(0, device=TEST_DEVICE, dtype=torch.long)
    pairs = PairIndices(empty, empty, empty, empty) if supplied else None
    loss = NPairsLoss()(embeddings, labels, pairs)
    loss.backward()
    assert loss.item() == 0
    torch.testing.assert_close(embeddings.grad, torch.zeros_like(embeddings))

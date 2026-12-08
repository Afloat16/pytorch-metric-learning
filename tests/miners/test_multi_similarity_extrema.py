import pytest
import torch

from pytorch_metric_learning.distances import CosineSimilarity, LpDistance
from pytorch_metric_learning.losses import MultiSimilarityLoss
from pytorch_metric_learning.miners import MultiSimilarityMiner
from pytorch_metric_learning.types import PairIndices

from .. import TEST_DEVICE, TEST_DTYPES


def reference_pairs(mat, positives, negatives, inverted, epsilon):
    selected = [[], []]
    for anchor in range(len(mat)):
        pos = [p for a, p in positives if a == anchor]
        neg = [n for a, n in negatives if a == anchor]
        if not pos or not neg:
            continue
        positive_scores = [mat[anchor, p].item() for p in pos]
        negative_scores = [mat[anchor, n].item() for n in neg]
        hardest_pos = min(positive_scores) if inverted else max(positive_scores)
        hardest_neg = max(negative_scores) if inverted else min(negative_scores)
        selected[0].extend(
            (anchor, p)
            for p in pos
            if (
                mat[anchor, p] - epsilon < hardest_neg
                if inverted
                else mat[anchor, p] + epsilon > hardest_neg
            )
        )
        selected[1].extend(
            (anchor, n)
            for n in neg
            if (
                mat[anchor, n] + epsilon > hardest_pos
                if inverted
                else mat[anchor, n] - epsilon < hardest_pos
            )
        )
    return [set(pairs) for pairs in selected]


def pair_sets(pairs):
    return [
        set(zip(pairs[i].tolist(), pairs[i + 1].tolist(), strict=True)) for i in (0, 2)
    ]


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("rectangular", [False, True])
@pytest.mark.parametrize("restricted", [False, True])
def test_mined_pairs_match_per_anchor_extrema(dtype, inverted, rectangular, restricted):
    labels = torch.tensor([3, 3, 9, 8, 9, 21], device=TEST_DEVICE)
    ref_labels = torch.tensor([3, 8, 3, 9, 8, 40, 9], device=TEST_DEVICE)
    if not rectangular:
        ref_labels = labels
    mat = torch.randn(len(labels), len(ref_labels), device=TEST_DEVICE, dtype=dtype)
    embeddings = torch.zeros(len(labels), 2, device=TEST_DEVICE, dtype=dtype)
    references = torch.zeros(len(ref_labels), 2, device=TEST_DEVICE, dtype=dtype)
    positives, negatives = [], []
    for a, label in enumerate(labels.tolist()):
        for other, ref_label in enumerate(ref_labels.tolist()):
            if not rectangular and a == other:
                continue
            if restricted and (a + other) % 3 == 0:
                continue
            (positives if label == ref_label else negatives).append((a, other))
    candidates = None
    if restricted:
        candidates = PairIndices(
            *(
                torch.tensor(indices, device=TEST_DEVICE)
                for indices in (
                    [a for a, _ in positives],
                    [p for _, p in positives],
                    [a for a, _ in negatives],
                    [n for _, n in negatives],
                )
            )
        )
    distance = CosineSimilarity() if inverted else LpDistance()
    miner = MultiSimilarityMiner(distance=distance)
    actual = miner(
        embeddings,
        labels,
        candidates,
        ref_emb=references if rectangular else None,
        ref_labels=ref_labels if rectangular else None,
        mat=mat,
    )
    assert pair_sets(actual) == reference_pairs(
        mat, positives, negatives, inverted, 0.1
    )


@pytest.mark.parametrize("dtype", TEST_DTYPES)
@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("kind", ["positive-only", "negative-only", "empty"])
def test_missing_candidate_group_produces_no_pairs(dtype, inverted, kind):
    labels = torch.tensor([0, 0, 1], device=TEST_DEVICE)
    embeddings = torch.zeros(3, 2, device=TEST_DEVICE, dtype=dtype)
    limit = torch.finfo(dtype).max
    mat = torch.full((3, 3), limit, device=TEST_DEVICE, dtype=dtype)
    one, two, empty = (
        torch.tensor(x, device=TEST_DEVICE, dtype=torch.long) for x in ([0], [1], [])
    )
    positives = (one, two) if kind == "positive-only" else (empty, empty)
    negatives = (one, two) if kind == "negative-only" else (empty, empty)
    pairs = PairIndices(*positives, *negatives)
    miner = MultiSimilarityMiner(
        distance=CosineSimilarity() if inverted else LpDistance()
    )
    assert all(len(x) == 0 for x in miner(embeddings, labels, pairs, mat=mat))


def test_mined_loss_values_and_gradients_agree_with_reference_pairs():
    labels = torch.tensor([0, 0, 1, 1, 2, 2], device=TEST_DEVICE)
    embeddings = torch.randn(
        6, 5, device=TEST_DEVICE, dtype=torch.float64, requires_grad=True
    )
    mat = CosineSimilarity()(embeddings).detach()
    positives = [
        (a, p) for a in range(6) for p in range(6) if a != p and labels[a] == labels[p]
    ]
    negatives = [(a, n) for a in range(6) for n in range(6) if labels[a] != labels[n]]
    selected = reference_pairs(mat, positives, negatives, True, 0.1)
    expected_pairs = PairIndices(
        *(
            torch.tensor(indices, device=TEST_DEVICE, dtype=torch.long)
            for indices in (
                [a for a, _ in sorted(selected[0])],
                [p for _, p in sorted(selected[0])],
                [a for a, _ in sorted(selected[1])],
                [n for _, n in sorted(selected[1])],
            )
        )
    )
    loss = MultiSimilarityLoss()
    actual = loss(embeddings, labels, MultiSimilarityMiner()(embeddings, labels))
    expected = loss(embeddings, labels, expected_pairs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, embeddings)[0],
        torch.autograd.grad(expected, embeddings)[0],
    )

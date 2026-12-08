from collections import Counter

import pytest
import torch

from pytorch_metric_learning.distances import LpDistance
from pytorch_metric_learning.losses import ContrastiveLoss
from pytorch_metric_learning.miners import UniformHistogramMiner
from pytorch_metric_learning.types import PairIndices

from .. import TEST_DEVICE


def test_unequal_bins_sample_each_candidate_uniformly_with_replacement():
    torch.manual_seed(2837)
    values = [0.0, 0.4, 0.4, 0.8, 0.8, 0.8, 0.8, 0.8, 1.0]
    distances = torch.tensor(values, device=TEST_DEVICE)
    anchors = torch.arange(len(values), device=TEST_DEVICE) + 100
    others = torch.arange(len(values), device=TEST_DEVICE) + 200
    per_bin = 20_000
    selected_anchors, selected_others = UniformHistogramMiner(
        num_bins=10
    ).uniformly_distributed_pairs(distances, anchors, others, per_bin)

    assert torch.equal(
        selected_others - selected_anchors, torch.full_like(selected_anchors, 100)
    )
    counts = Counter((selected_others - 200).tolist())
    for members in ([0], [1, 2], [3, 4, 5, 6, 7], [8]):
        assert sum(counts[index] for index in members) == per_bin
        expected = per_bin / len(members)
        tolerance = 7 * (expected * (1 - 1 / len(members))) ** 0.5
        for index in members:
            assert abs(counts[index] - expected) <= tolerance


def test_repeated_candidates_retain_their_sampling_multiplicity():
    torch.manual_seed(2837)
    distances = torch.ones(4, device=TEST_DEVICE)
    anchors = torch.tensor([1, 2, 2, 3], dtype=torch.int32, device=TEST_DEVICE)
    others = torch.tensor([4, 5, 5, 6], dtype=torch.int32, device=TEST_DEVICE)
    actual_anchors, actual_others = UniformHistogramMiner().uniformly_distributed_pairs(
        distances, anchors, others, 20_000
    )
    assert actual_anchors.dtype == actual_others.dtype == torch.int32
    assert torch.equal(
        actual_others - actual_anchors, torch.full_like(actual_anchors, 3)
    )
    counts = Counter(actual_others.tolist())
    for index, expected in ((4, 5000), (5, 10_000), (6, 5000)):
        assert abs(counts[index] - expected) < 500


def test_draws_are_reproducible_and_restricted_to_supplied_pairs():
    embeddings = torch.ones(2, 1, device=TEST_DEVICE)
    reference = torch.ones(4, 1, device=TEST_DEVICE)
    labels = torch.tensor([0, 1], device=TEST_DEVICE)
    ref_labels = torch.tensor([0, 1, 0, 1], device=TEST_DEVICE)
    candidates = PairIndices(
        torch.tensor([0, 1, 0], device=TEST_DEVICE),
        torch.tensor([0, 1, 2], device=TEST_DEVICE),
        torch.tensor([0, 1, 1], device=TEST_DEVICE),
        torch.tensor([1, 0, 2], device=TEST_DEVICE),
    )
    matrix = torch.tensor(
        [[0.1, 0.2, 0.9, 0.6], [0.5, 0.7, 0.8, 0.3]], device=TEST_DEVICE
    )
    miner = UniformHistogramMiner(num_bins=3, pos_per_bin=11, neg_per_bin=17)
    draws = []
    for _ in range(2):
        torch.manual_seed(92)
        draws.append(
            miner(embeddings, labels, candidates, reference, ref_labels, mat=matrix)
        )
    for first, second in zip(*draws, strict=True):
        assert torch.equal(first, second)
    for offset in (0, 2):
        actual = set(
            zip(draws[0][offset].tolist(), draws[0][offset + 1].tolist(), strict=True)
        )
        allowed = set(
            zip(
                candidates[offset].tolist(),
                candidates[offset + 1].tolist(),
                strict=True,
            )
        )
        assert actual <= allowed


def test_sampled_contrastive_objective_and_gradients_match_euclidean_formula():
    if TEST_DEVICE.type == "mps":
        pytest.skip("float64 is not supported on MPS")
    torch.manual_seed(1337)
    embeddings = torch.tensor(
        [[0.0, 0.0], [0.1, 0.3], [0.4, 0.2], [0.6, 0.1], [0.9, 0.5]],
        dtype=torch.float64,
        device=TEST_DEVICE,
        requires_grad=True,
    )
    labels = torch.tensor([0, 0, 1, 1, 2], device=TEST_DEVICE)
    distance = LpDistance(normalize_embeddings=False)
    pairs = UniformHistogramMiner(
        num_bins=4, pos_per_bin=5, neg_per_bin=7, distance=distance
    )(embeddings, labels)
    actual = ContrastiveLoss(pos_margin=0.0, neg_margin=1.0, distance=distance)(
        embeddings, labels, pairs
    )
    expected = embeddings.new_zeros(())
    for offset in (0, 2):
        a, b = pairs[offset], pairs[offset + 1]
        lengths = ((embeddings[a] - embeddings[b]).square().sum(1)).sqrt()
        terms = lengths if offset == 0 else (1 - lengths).clamp_min(0)
        positive_terms = terms[terms > 0]
        expected = expected + positive_terms.mean()
    actual_gradient = torch.autograd.grad(actual, embeddings, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, embeddings)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        actual_gradient, expected_gradient, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("count", [0, -1])
def test_nonpositive_sample_counts_are_rejected(count):
    distances = torch.tensor([0.1, 0.9], device=TEST_DEVICE)
    indices = torch.arange(2, device=TEST_DEVICE)
    with pytest.raises(RuntimeError, match="n_sample"):
        UniformHistogramMiner().uniformly_distributed_pairs(
            distances, indices, indices, count
        )

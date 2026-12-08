import math

import pytest
import torch

from pytorch_metric_learning.evaluation import RetrievalInputs, ndcg

from .. import TEST_DEVICE


@pytest.mark.parametrize("depth", [1, 7, 64, None])
@pytest.mark.parametrize("self_search", [False, True])
@pytest.mark.parametrize("own_gain", [0.0, 4.0, 8.0])
def test_truncated_ideal_matches_full_gallery_order(depth, self_search, own_gain):
    size = 129
    values = [(index * 17) % 9 for index in range(size)]
    values[0] = own_gain
    gains = torch.tensor(values, device=TEST_DEVICE, dtype=torch.float64)
    order = list(range(size - 1, int(self_search) - 1, -1))
    query = torch.tensor([0], device=TEST_DEVICE)
    neighbors = torch.tensor([order], device=TEST_DEVICE)
    inputs = RetrievalInputs(
        query,
        neighbors,
        neighbors == query[:, None],
        torch.tensor([0], device=TEST_DEVICE),
        torch.arange(size, device=TEST_DEVICE),
        self_search,
    )
    actual = ndcg(inputs, lambda query, reference: gains[reference], k=depth)
    selected_depth = len(order) if depth is None else min(depth, len(order))
    discounts = [1 / math.log2(rank + 2) for rank in range(selected_depth)]
    ideal = sorted(values[int(self_search) :], reverse=True)[:selected_depth]
    numerator = sum(
        values[index] * discount
        for index, discount in zip(order[:selected_depth], discounts, strict=True)
    )
    denominator = sum(
        value * discount for value, discount in zip(ideal, discounts, strict=True)
    )
    torch.testing.assert_close(
        actual, actual.new_tensor([numerator / denominator]), rtol=1e-14, atol=1e-14
    )

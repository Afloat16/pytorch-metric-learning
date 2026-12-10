import math

import pytest
import torch

from pytorch_metric_learning.miners import AngularMiner
from pytorch_metric_learning.types import TripletIndices

from .. import TEST_DEVICE


def scalar_rows(embeddings):
    eps = max(1e-12, torch.finfo(embeddings.dtype).tiny)
    return [
        [value / max(math.hypot(*row), eps) for value in row]
        for row in embeddings.tolist()
    ]


def scalar_kept(embeddings, reference, candidates, alpha):
    queries, references = scalar_rows(embeddings), scalar_rows(reference)
    selected = []
    for anchor, positive, negative in candidates:
        a, p, n = queries[anchor], references[positive], references[negative]
        ap = math.dist(a, p)
        nc = math.dist(n, [(x + y) / 2 for x, y in zip(a, p, strict=True)])
        angle = math.atan2(ap, 2 * nc)
        if angle > math.radians(alpha):
            selected.append((anchor, positive, negative))
    return selected


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("reference_kind", ["self", "separate", "same_tensor"])
@pytest.mark.parametrize("restricted", [False, True])
def test_normalization_preserves_ordered_triplets(dtype, reference_kind, restricted):
    generator = torch.Generator().manual_seed(29)
    embeddings = torch.randn(5, 7, generator=generator).T.to(TEST_DEVICE, dtype)
    query_labels = [0, 1, 0, 2, 1, 0, 3]
    if reference_kind == "separate":
        reference = torch.randn(5, 9, generator=generator).T.to(TEST_DEVICE, dtype)
        reference_labels = [3, 2, 1, 0, 1, 2, 0, 3, 0]
    else:
        reference, reference_labels = embeddings, query_labels
    candidates = [
        (a, p, n)
        for a, label in enumerate(query_labels)
        for p, positive in enumerate(reference_labels)
        for n, negative in enumerate(reference_labels)
        if label == positive
        and label != negative
        and (reference_kind != "self" or a != p)
    ]
    indices = None
    if restricted:
        candidates = candidates[::3][::-1] + candidates[::3]
        indices = TripletIndices(
            *torch.tensor(candidates, device=TEST_DEVICE).T.unbind()
        )
    labels = torch.tensor(query_labels, device=TEST_DEVICE)
    refs = None if reference_kind == "self" else reference
    ref_labels = (
        None
        if reference_kind == "self"
        else torch.tensor(reference_labels, device=TEST_DEVICE)
    )
    for alpha in (15, 65):
        result = AngularMiner(alpha)(embeddings, labels, indices, refs, ref_labels)
        expected = scalar_kept(embeddings, reference, candidates, alpha)
        assert list(zip(*(x.tolist() for x in result), strict=True)) == expected


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [0.0, 1e-8, 1.0, 10000.0])
@pytest.mark.parametrize("repetitions", [1, 3])
def test_reused_normalization_preserves_scaled_rows(dtype, scale, repetitions):
    values = [[1, 0], [0, 1], [-1, 0], [0, -1], [0.3, 0.4]]
    embeddings = torch.tensor(values, dtype=dtype, device=TEST_DEVICE) * scale
    labels = torch.tensor([0, 0, 1, 1, 2], device=TEST_DEVICE)
    candidates = [(0, 1, 2), (0, 1, 4), (2, 3, 0), (2, 3, 4)] * repetitions
    indices = TripletIndices(*torch.tensor(candidates, device=TEST_DEVICE).T.unbind())
    actual = AngularMiner(25)(embeddings, labels, indices)
    expected = scalar_kept(embeddings, embeddings, candidates, 25)
    assert list(zip(*(x.tolist() for x in actual), strict=True)) == expected

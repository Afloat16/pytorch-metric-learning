import pytest
import torch

from pytorch_metric_learning.losses import SmoothAPLoss
from pytorch_metric_learning.types import PairIndices

from .. import TEST_DEVICE


def matrix_reference(matrix, labels, temperature, weights):
    values = []
    for query, label in enumerate(labels):
        positives = [i for i, other in enumerate(labels) if other == label]
        if len(positives) < 2:
            continue
        precision = []
        for target in positives:
            all_rank = matrix.new_ones(())
            positive_rank = matrix.new_ones(())
            for candidate in range(len(labels)):
                if candidate == target:
                    continue
                probability = torch.sigmoid(
                    (matrix[query, candidate] - matrix[query, target]) / temperature
                )
                all_rank = all_rank + probability
                if labels[candidate] == label:
                    positive_rank = positive_rank + probability
            precision.append(positive_rank / all_rank)
        values.append((1 - torch.stack(precision).mean()) * weights[query])
    return torch.stack(values)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("temperature", [0.01, 0.2, 2.0])
@pytest.mark.parametrize("weighted", [False, True])
def test_positive_ranks_preserve_matrix_terms_and_gradients(
    dtype, temperature, weighted
):
    labels = [-3, 2, -3, 8, 2, -3, 21]
    generator = torch.Generator().manual_seed(56)
    matrix = torch.rand(7, 7, generator=generator, dtype=torch.float64)
    matrix = matrix.to(device=TEST_DEVICE, dtype=dtype).requires_grad_()
    reference = matrix.detach().double().requires_grad_()
    embeddings = torch.zeros(7, 3, device=TEST_DEVICE, dtype=dtype)
    indices = None
    weights = [1.0] * 7
    if weighted:
        indices = PairIndices(
            *[
                torch.tensor(x, device=TEST_DEVICE)
                for x in ([0, 0, 3], [2, 4, 1], [0, 3], [6, 5])
            ]
        )
        weights = [1, 1 / 3, 1 / 3, 2 / 3, 1 / 3, 1 / 3, 1 / 3]
        weights = torch.tensor(weights, dtype=torch.float32).to(dtype).tolist()
    objective = SmoothAPLoss(temperature=temperature)
    label_tensor = torch.tensor(labels, device=TEST_DEVICE)
    terms = objective.loss_terms(embeddings, label_tensor, indices, mat=matrix)["loss"]
    expected = matrix_reference(reference, labels, temperature, weights)
    assert isinstance(terms["indices"], torch.Tensor)
    assert terms["indices"].tolist() == [0, 1, 2, 4, 5]
    assert terms["losses"].dtype == dtype
    tolerance = {
        torch.float16: 3e-3,
        torch.bfloat16: 2e-2,
        torch.float32: 2e-6,
        torch.float64: 2e-12,
    }[dtype]
    torch.testing.assert_close(
        terms["losses"].double(), expected, atol=tolerance, rtol=tolerance
    )
    actual = objective(embeddings, label_tensor, indices, mat=matrix)
    torch.testing.assert_close(
        actual.double(), expected.mean(), atol=tolerance, rtol=tolerance
    )
    actual_gradient = torch.autograd.grad(actual, matrix)[0]
    expected_gradient = torch.autograd.grad(expected.mean(), reference)[0]
    torch.testing.assert_close(
        actual_gradient.double(), expected_gradient, atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        actual_gradient[[3, 6]], torch.zeros_like(actual_gradient[[3, 6]])
    )
    assert torch.count_nonzero(actual_gradient[:, [3, 6]]) > 0


@pytest.mark.parametrize("labels", [[], [1], [1, 2, 3], [1, 1, 1]])
def test_no_ranked_queries_or_negatives_preserve_zero_gradient(labels):
    embeddings = torch.randn(
        len(labels), 4, dtype=torch.float64, device=TEST_DEVICE, requires_grad=True
    )
    actual = SmoothAPLoss()(
        embeddings, torch.tensor(labels, dtype=torch.long, device=TEST_DEVICE)
    )
    torch.testing.assert_close(actual, actual.new_zeros(()))
    gradient = torch.autograd.grad(actual, embeddings)[0]
    torch.testing.assert_close(gradient, torch.zeros_like(embeddings))

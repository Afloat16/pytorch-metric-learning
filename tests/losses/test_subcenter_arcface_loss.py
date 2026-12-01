import math
import unittest

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from pytorch_metric_learning.distances import CosineSimilarity
from pytorch_metric_learning.losses import ArcFaceLoss, SubCenterArcFaceLoss
from pytorch_metric_learning.types import SubCenterOutliers

from .. import TEST_DEVICE, TEST_DTYPES, helpers


def outliers_by_class(embeddings, labels, centers, threshold, offset=0):
    rows = embeddings.detach().double().cpu().tolist()
    weights = centers.detach().double().cpu().tolist()
    classes = labels.cpu().tolist()
    scores = []
    votes = [[0] * len(group) for group in weights]
    for row, label in zip(rows, classes, strict=True):
        row_norm = max(math.sqrt(math.fsum(x * x for x in row)), 1e-12)
        similarities = []
        for center in weights[label]:
            center_norm = max(math.sqrt(math.fsum(x * x for x in center)), 1e-12)
            similarities.append(
                math.fsum(x * y for x, y in zip(row, center, strict=True))
                / (row_norm * center_norm)
                + offset
            )
        nearest = max(range(len(similarities)), key=similarities.__getitem__)
        votes[label][nearest] += 1
        scores.append(similarities)
    dominant = [max(range(len(counts)), key=counts.__getitem__) for counts in votes]
    outliers = [
        index
        for index, (label, similarities) in enumerate(zip(classes, scores, strict=True))
        if similarities[dominant[label]] < math.cos(threshold)
    ]
    selected = centers[torch.arange(len(weights), device=centers.device), dominant]
    return labels.new_tensor(outliers), selected


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("sub_centers", [1, 3, 4])
@pytest.mark.parametrize("threshold", [0.0, math.radians(75), math.pi])
def test_outliers_match_class_votes_with_ties_and_absent_classes(
    dtype, sub_centers, threshold
):
    model = SubCenterArcFaceLoss(4, 3, sub_centers=sub_centers).to(TEST_DEVICE, dtype)
    centers = torch.tensor(
        [
            [[2, 0, 0], [0, 3, 0], [-4, 0, 0], [0, -5, 0]],
            [[0, 0, 7], [0, 0, -3], [0, 2, 0], [0, -4, 0]],
            [[1, 2, 3], [4, 1, 2], [-2, 1, 0], [0, 3, 4]],
            [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        ],
        device=TEST_DEVICE,
        dtype=dtype,
    )[:, :sub_centers]
    with torch.no_grad():
        model.weight.copy_(centers.reshape(-1, 3))
    embeddings = torch.tensor(
        [[3, 0, 0], [4, 1, 0], [0, 3, 0], [-2, 0, 0], [0, -2, 0], [0, 3, 0], [0, 0, 0]],
        device=TEST_DEVICE,
        dtype=dtype,
        requires_grad=True,
    )
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 3], device=TEST_DEVICE)
    expected = outliers_by_class(embeddings, labels, centers, threshold)
    actual = model.get_outliers(embeddings, labels, threshold)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)
        assert not observed.requires_grad
    torch.testing.assert_close(model.weight, centers.reshape(-1, 3), rtol=0, atol=0)


def test_outlier_workspace_does_not_scale_with_query_class_product():
    rows, classes, dimensions, sub_centers = 128, 256, 8, 3
    torch.manual_seed(19)
    model = SubCenterArcFaceLoss(classes, dimensions, sub_centers=sub_centers).to(
        TEST_DEVICE
    )
    embeddings = torch.randn(rows, dimensions, device=TEST_DEVICE)
    labels = torch.arange(rows, device=TEST_DEVICE) % classes
    budget = 2 * max(rows, classes) * sub_centers * dimensions

    class TensorBudget(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            values = result if isinstance(result, tuple | list) else (result,)
            for value in values:
                if isinstance(value, torch.Tensor):
                    assert value.numel() <= budget
            return result

    threshold = math.radians(75)
    expected = outliers_by_class(
        embeddings,
        labels,
        model.weight.view(classes, sub_centers, dimensions),
        threshold,
    )
    with TensorBudget():
        actual = model.get_outliers(embeddings, labels, threshold)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_outlier_distances_keep_custom_pairwise_contract():
    class OffsetCosine(CosineSimilarity):
        def compute_mat(self, query_emb, ref_emb):
            return super().compute_mat(query_emb, ref_emb) + 0.25

        def pairwise_distance(self, query_emb, ref_emb):
            return super().pairwise_distance(query_emb, ref_emb) + 0.25

    torch.manual_seed(21)
    model = SubCenterArcFaceLoss(3, 4, distance=OffsetCosine()).to(TEST_DEVICE)
    embeddings = torch.randn(7, 4, device=TEST_DEVICE)
    labels = torch.tensor([0, 0, 0, 1, 1, 2, 2], device=TEST_DEVICE)
    threshold = math.radians(75)
    expected = outliers_by_class(
        embeddings, labels, model.weight.view(3, 3, 4), threshold, offset=0.25
    )
    actual = model.get_outliers(embeddings, labels, threshold)
    for observed, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_outlier_empty_batch_returns_first_centers():
    model = SubCenterArcFaceLoss(4, 5, sub_centers=3).to(TEST_DEVICE)
    embeddings = torch.empty(0, 5, device=TEST_DEVICE)
    labels = torch.empty(0, dtype=torch.long, device=TEST_DEVICE)
    actual = model.get_outliers(embeddings, labels)
    assert actual.outliers.shape == (0,)
    torch.testing.assert_close(
        actual.dominant_centers, model.weight[::3], rtol=0, atol=0
    )


def test_outlier_autocast_preserves_votes_and_raw_centers():
    model = SubCenterArcFaceLoss(2, 2, sub_centers=2).to(TEST_DEVICE)
    weights = torch.tensor([[3.0, 0], [0, 4], [0, 2], [-5, 0]], device=TEST_DEVICE)
    with torch.no_grad():
        model.weight.copy_(weights)
    embeddings = torch.tensor([[1.0, 0], [0, 1], [1, 0], [0, 1]], device=TEST_DEVICE)
    labels = torch.tensor([0, 0, 0, 1], device=TEST_DEVICE)
    with torch.autocast(TEST_DEVICE.type):
        actual = model.get_outliers(embeddings, labels)
    torch.testing.assert_close(actual.outliers, labels.new_tensor([1]))
    torch.testing.assert_close(actual.dominant_centers, weights[[0, 2]], rtol=0, atol=0)


class TestSubCenterArcFaceLoss(unittest.TestCase):
    def test_subcenter_arcface_loss(self):
        batch_size = 64
        embedding_size = 32
        margin = np.radians(30)
        scale = 64
        num_classes = 10
        for dtype in TEST_DTYPES:
            for sub_centers in [1, 3, 4]:
                loss_func = SubCenterArcFaceLoss(
                    margin=margin,
                    scale=scale,
                    num_classes=num_classes,
                    embedding_size=embedding_size,
                    sub_centers=sub_centers,
                ).to(TEST_DEVICE, dtype)

                embeddings = (
                    torch.randn(batch_size, embedding_size).to(TEST_DEVICE).type(dtype)
                )
                labels = torch.randint(low=0, high=num_classes, size=(batch_size,)).to(
                    TEST_DEVICE
                )
                self.assertTrue(loss_func.weight.shape[0] == num_classes * sub_centers)

                loss = loss_func(embeddings, labels)
                loss.backward()

                weights = F.normalize(
                    loss_func.weight.detach().double(), p=2, dim=1
                ).t()
                cosines = torch.matmul(
                    F.normalize(embeddings.detach().double()), weights
                )
                cosines, _ = cosines.view(-1, num_classes, sub_centers).max(dim=2)
                logits = cosines.clone()

                for i, c in enumerate(labels):
                    acos = torch.acos(torch.clamp(logits[i, c], -1, 1))
                    logits[i, c] = torch.cos(acos + margin)

                correct_loss = F.cross_entropy(logits * scale, labels)
                helpers.assert_close(loss, correct_loss, dtype, atol=1e-8)

                if sub_centers == 1:
                    regular_arcface = ArcFaceLoss(
                        margin=margin,
                        scale=scale,
                        num_classes=num_classes,
                        embedding_size=embedding_size,
                    ).to(TEST_DEVICE, dtype)
                    regular_arcface.weight = loss_func.weight
                    regular_arcface_loss = regular_arcface(embeddings, labels)
                    self.assertTrue(
                        torch.isclose(
                            loss, regular_arcface_loss, rtol=helpers.rtol(dtype)
                        )
                    )

                logits_out = loss_func.get_logits(embeddings)
                self.assertTrue(
                    logits_out.shape == torch.Size([batch_size, num_classes])
                )
                helpers.assert_close(logits_out / scale, cosines, dtype)

    def test_inference_subcenter_arcface(self):
        batch_size = 64
        embedding_size = 32
        margin = np.radians(30)
        scale = 64
        num_classes = 10
        sub_centers = 3
        for dtype in TEST_DTYPES:
            for threshold in [75, 90, 180]:
                loss_func = (
                    SubCenterArcFaceLoss(
                        margin=margin,
                        scale=scale,
                        num_classes=num_classes,
                        embedding_size=embedding_size,
                        sub_centers=sub_centers,
                    )
                    .to(TEST_DEVICE, dtype)
                    .to(TEST_DEVICE)
                )
                embeddings = (
                    torch.randn(batch_size, embedding_size).to(TEST_DEVICE).type(dtype)
                )
                labels = torch.randint(low=0, high=num_classes, size=(batch_size,)).to(
                    TEST_DEVICE
                )

                result = loss_func.get_outliers(
                    embeddings, labels, threshold_radians=math.radians(threshold)
                )
                self.assertIsInstance(result, SubCenterOutliers)
                outliers, dominant_centers = result.outliers, result.dominant_centers

                if threshold == 180:
                    self.assertTrue(len(outliers) == 0)
                    continue
                self.assertTrue(len(outliers) < len(labels))
                self.assertTrue(
                    dominant_centers.shape == torch.Size([num_classes, embedding_size])
                )

                cos_threshold = math.cos(math.pi * threshold / 180.0)
                distances = torch.mm(
                    F.normalize(embeddings), F.normalize(dominant_centers, dim=1).t()
                )
                outliers_labels = labels[outliers]
                outliers_distances = distances[outliers, outliers_labels]
                self.assertTrue((outliers_distances < cos_threshold).all())

                all_indices = torch.arange(len(labels), device=TEST_DEVICE)
                normal_indices = torch.masked_select(
                    all_indices, distances[all_indices, labels] >= cos_threshold
                )
                self.assertTrue(
                    normal_indices.shape[0] + outliers.shape[0] == labels.shape[0]
                )
                self.assertTrue(
                    len(
                        np.intersect1d(
                            normal_indices.cpu().numpy(), outliers.cpu().numpy()
                        )
                    )
                    == 0
                )

    def test_reducer_subcenter_arcface(self):

        arcfaceloss = SubCenterArcFaceLoss(
            num_classes=10,
            sub_centers=3,
            embedding_size=64,
        ).to(TEST_DEVICE)

        emb = torch.randn(4, 64, device=TEST_DEVICE)
        result = arcfaceloss.loss_terms(emb, torch.arange(4, device=TEST_DEVICE))

        self.assertTrue(isinstance(result, dict))
        self.assertTrue(result["loss"]["losses"].shape[0] == 4)

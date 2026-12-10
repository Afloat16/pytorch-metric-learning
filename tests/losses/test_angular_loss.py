import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from pytorch_metric_learning.losses import AngularLoss

from .. import TEST_DEVICE, TEST_DTYPES, helpers
from ..helpers import angle_to_coord
from .utils import get_triplet_embeddings_with_ref


class TestAngularLoss(unittest.TestCase):
    def test_angular_loss_without_ref(self):
        for dtype in TEST_DTYPES:
            embeddings = torch.randn(
                5, 32, requires_grad=True, device=TEST_DEVICE, dtype=dtype
            )
            embeddings = torch.nn.functional.normalize(embeddings)
            labels = torch.tensor([0, 0, 1, 1, 2], dtype=torch.long).to(TEST_DEVICE)

            triplets = [
                (0, 1, 2),
                (0, 1, 3),
                (0, 1, 4),
                (1, 0, 2),
                (1, 0, 3),
                (1, 0, 4),
                (2, 3, 0),
                (2, 3, 1),
                (2, 3, 4),
                (3, 2, 0),
                (3, 2, 1),
                (3, 2, 4),
            ]

            self.helper(embeddings, labels, triplets, dtype)

    def test_angular_loss_with_ref(self):
        for dtype in TEST_DTYPES:
            (
                embeddings,
                labels,
                ref_emb,
                ref_labels,
                triplets,
            ) = get_triplet_embeddings_with_ref(dtype, TEST_DEVICE)

            self.helper(embeddings, labels, triplets, dtype, ref_emb, ref_labels)

    def helper(
        self, embeddings, labels, triplets, dtype, ref_emb=None, ref_labels=None
    ):
        loss_func = AngularLoss(alpha=40)
        loss = loss_func(embeddings, labels, ref_emb=ref_emb, ref_labels=ref_labels)
        loss.backward()
        sq_tan_alpha = (
            torch.tan(torch.tensor(np.radians(40), dtype=dtype).to(TEST_DEVICE)) ** 2
        )
        correct_losses = torch.zeros(4, dtype=dtype, device=TEST_DEVICE)
        for a, p, n in triplets:
            anchor = embeddings[a]
            if ref_emb is not None:
                positive, negative = ref_emb[p], ref_emb[n]
            else:
                positive, negative = embeddings[p], embeddings[n]
            exponent = 4 * sq_tan_alpha * torch.matmul(
                anchor + positive, negative
            ) - 2 * (1 + sq_tan_alpha) * torch.matmul(anchor, positive)
            correct_losses[a] += torch.exp(exponent)
        total_loss = torch.log(1 + correct_losses).mean()
        self.assertTrue(torch.isclose(loss, total_loss, rtol=1e-2))

    def test_with_no_valid_triplets(self):
        loss_func = AngularLoss(alpha=40)
        for dtype in TEST_DTYPES:
            embedding_angles = [0, 20, 40, 60, 80]
            embeddings = torch.tensor(
                [angle_to_coord(a) for a in embedding_angles],
                requires_grad=True,
                dtype=dtype,
            ).to(TEST_DEVICE)
            labels = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long).to(TEST_DEVICE)
            loss = loss_func(embeddings, labels)
            loss.backward()
            self.assertEqual(loss, 0)


class TestAngularLossNormalization(unittest.TestCase):
    def test_negatives_are_normalized_like_anchors_and_positives(self):
        torch.manual_seed(5)
        embeddings = 3 * torch.randn(6, 4, dtype=torch.float64, device=TEST_DEVICE)
        labels = torch.tensor([0, 0, 1, 1, 2, 2]).to(TEST_DEVICE)
        alpha = 40
        loss = AngularLoss(alpha=alpha)(embeddings, labels)
        x = F.normalize(embeddings, dim=1)
        tan_sq = math.tan(math.radians(alpha)) ** 2
        terms = []
        for a in range(6):
            for p in range(6):
                if a == p or labels[a] != labels[p]:
                    continue
                f = [
                    4 * tan_sq * (x[a] + x[p]) @ x[n] - 2 * (1 + tan_sq) * x[a] @ x[p]
                    for n in range(6)
                    if labels[n] != labels[a]
                ]
                terms.append(torch.log1p(torch.exp(torch.stack(f)).sum()))
        torch.testing.assert_close(loss, torch.stack(terms).mean())
        torch.testing.assert_close(AngularLoss(alpha=alpha)(x, labels), loss)


class TestAngularLossMinedPairs(unittest.TestCase):
    def test_positive_only_miner_uses_label_negatives(self):
        torch.manual_seed(2)
        embeddings = torch.randn(6, 4)
        labels = torch.tensor([0, 0, 1, 1, 2, 0], device=TEST_DEVICE)
        anchors = torch.tensor([0, 2, 5], device=TEST_DEVICE)
        positives = torch.tensor([1, 3, 0], device=TEST_DEVICE)
        empty = torch.empty(0, dtype=torch.long, device=TEST_DEVICE)
        mined = (anchors, positives, empty, empty)
        sq_tan = math.tan(math.radians(40)) ** 2

        def reference(x):
            x = F.normalize(x, dim=1)
            losses = []
            for a, p in zip(anchors.tolist(), positives.tolist(), strict=True):
                exponents = [
                    4 * sq_tan * torch.dot(x[a] + x[p], x[n])
                    - 2 * (1 + sq_tan) * torch.dot(x[a], x[p])
                    for n in range(len(x))
                    if labels[n] != labels[a]
                ]
                losses.append(torch.log(1 + torch.exp(torch.stack(exponents)).sum()))
            return torch.stack(losses).mean()

        for dtype in TEST_DTYPES:
            with self.subTest(dtype=dtype):
                loss = helpers.assert_matches_float64(
                    lambda x: AngularLoss(alpha=40)(x, labels, mined),
                    reference,
                    [embeddings],
                    dtype,
                )
                self.assertGreater(loss.item(), 0)


class TestAngularLossPrecision(unittest.TestCase):
    def check_unit_batch(self, count, negative, alpha, score, dtype, scale):
        anchor = [1.0] + [0.0] * (len(negative) - 1)
        embeddings = torch.tensor(
            [anchor] * count + [negative],
            dtype=dtype,
            device=TEST_DEVICE,
            requires_grad=True,
        )
        labels = torch.tensor([0] * count + [1], device=TEST_DEVICE)
        loss = AngularLoss(alpha=alpha)(embeddings, labels)
        (gradient,) = torch.autograd.grad(loss * scale, embeddings)
        tangent_squared = math.tan(math.radians(alpha)) ** 2
        slope = 8 * tangent_squared * scale / (1 + math.exp(-score))
        expected_gradient = torch.zeros_like(embeddings)
        expected_gradient[:count, 1:] = embeddings.new_tensor(
            [slope * coordinate / count for coordinate in negative[1:]]
        )
        expected_gradient[count] = embeddings.new_tensor(
            [
                slope * (axis - negative[0] * coordinate)
                for axis, coordinate in zip(anchor, negative, strict=True)
            ]
        )
        self.assertEqual(loss.dtype, dtype)
        tolerance = 0.01 if dtype in helpers.LOW_PRECISION else 2e-5
        torch.testing.assert_close(
            loss,
            embeddings.new_tensor(math.log1p(math.exp(score))),
            rtol=tolerance,
            atol=0,
        )
        torch.testing.assert_close(gradient, expected_gradient, rtol=tolerance, atol=0)

    def test_default_angle_preserves_gradients_from_many_positive_pairs(self):
        negative = [-0.75, 0.25, 0.25, 0.25, 0.5]
        score = -2 - 8 * math.tan(math.radians(40)) ** 2
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.check_unit_batch(128, negative, 40, score, dtype, 1.0)

    def test_angle_terms_can_cancel_before_large_scaling(self):
        negative = [0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5]
        for dtype, alpha in (
            (torch.float16, 89.9),
            (torch.bfloat16, 89),
            (torch.float32, 89.999),
            (torch.float64, 89.999),
        ):
            with self.subTest(dtype=dtype, alpha=alpha):
                self.check_unit_batch(2, negative, alpha, -2, dtype, 0.001)

    def test_cpu_autocast_preserves_separate_reference_gradients(self):
        query = torch.tensor([[1.0, 0.0]], requires_grad=True)
        reference = torch.tensor([[1.0, 0.0], [1.0, 4.0]], requires_grad=True)
        norm = math.sqrt(17)
        tangent_squared = math.tan(math.radians(55)) ** 2
        score = 8 * tangent_squared / norm - 2 * (1 + tangent_squared)
        slope = 8 * tangent_squared / (1 + math.exp(-score))
        expected_query = query.new_tensor([[0, 2 * slope / norm]])
        expected_reference = reference.new_tensor(
            [[0, 2 * slope / norm], [16 * slope / norm**3, -4 * slope / norm**3]]
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = AngularLoss(alpha=55)(
                query,
                torch.tensor([0]),
                ref_emb=reference,
                ref_labels=torch.tensor([0, 1]),
            )
        query_gradient, reference_gradient = torch.autograd.grad(
            loss, (query, reference)
        )
        torch.testing.assert_close(loss, query.new_tensor(math.log1p(math.exp(score))))
        torch.testing.assert_close(query_gradient, expected_query)
        torch.testing.assert_close(reference_gradient, expected_reference)

import unittest

import torch
from torch.overrides import TorchFunctionMode

from pytorch_metric_learning.losses import TripletMarginLoss
from pytorch_metric_learning.utils import _common

from .. import TEST_DEVICE, TEST_DTYPES


class TestCommonFunctions(unittest.TestCase):
    def test_zero_loss_preserves_value_dtype_and_gradient(self):
        for dtype in (*TEST_DTYPES, torch.bfloat16):
            values = torch.tensor(
                [[float("nan"), float("inf"), float("-inf")], [1, 2, 3]],
                dtype=dtype,
                device=TEST_DEVICE,
            )
            for view in (
                values,
                values.t(),
                values[:, ::2],
                values[:0].t(),
                values[0],
                values[0, 0],
            ):
                with self.subTest(dtype=dtype, shape=view.shape, stride=view.stride()):
                    embeddings = view.detach().requires_grad_()
                    loss = _common.zero_loss(embeddings)
                    self.assertEqual(loss.shape, torch.Size([]))
                    self.assertEqual(loss.dtype, dtype)
                    self.assertEqual(loss.device, embeddings.device)
                    self.assertEqual(loss.item(), 0)
                    loss.backward()
                    torch.testing.assert_close(
                        embeddings.grad, torch.zeros_like(embeddings)
                    )

    def test_empty_mined_loss_does_not_copy_strided_embeddings(self):
        embeddings = (
            torch.arange(8192, dtype=torch.float32, device=TEST_DEVICE)
            .reshape(128, 64)
            .t()
            .requires_grad_()
        )
        storage = embeddings.untyped_storage().data_ptr()

        class ScalarAllocationLimit(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                values = result if isinstance(result, tuple | list) else (result,)
                for value in values:
                    if isinstance(value, torch.Tensor):
                        allocation = value.untyped_storage()
                        assert allocation.data_ptr() == storage or (
                            allocation.nbytes() <= embeddings.element_size()
                        )
                return result

        empty = torch.empty(0, dtype=torch.long, device=TEST_DEVICE)
        loss_fn = TripletMarginLoss()
        with ScalarAllocationLimit():
            loss = loss_fn(embeddings, indices_tuple=(empty, empty, empty))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        torch.testing.assert_close(embeddings.grad, torch.zeros_like(embeddings))

    def test_check_shapes(self):
        three_dimensional_embeddings = torch.randn(32, 512, 3)
        labels = torch.randint(0, 10, size=(32,))
        loss_fn = TripletMarginLoss()
        self.assertRaises(
            ValueError, lambda: loss_fn(three_dimensional_embeddings, labels)
        )

        mismatched_embeddings = torch.randn(33, 512)
        self.assertRaises(ValueError, lambda: loss_fn(mismatched_embeddings, labels))

        embeddings = torch.randn(32, 512)
        two_dimensional_labels = labels.unsqueeze(1)
        self.assertRaises(
            ValueError, lambda: loss_fn(embeddings, two_dimensional_labels)
        )

        self.assertTrue(torch.is_tensor(loss_fn(embeddings, labels)))


if __name__ == "__main__":
    unittest.main()

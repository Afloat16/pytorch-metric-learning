from typing import Unpack

import torch
from torch import Tensor

from ..distances import BaseDistance, CosineSimilarity
from ..reducers import BaseReducer, DivisorReducer
from ..types import LossDict, RegularizerOptions
from ..utils import _common
from .base_regularizer import BaseRegularizer


class SparseCentersRegularizer(BaseRegularizer):
    same_class_mask: Tensor

    def __init__(
        self,
        num_classes: int,
        centers_per_class: int,
        **options: Unpack[RegularizerOptions],
    ) -> None:
        super().__init__(**options)
        if centers_per_class <= 1:
            raise ValueError("centers_per_class must be greater than one")
        _common.check_distance_type(self, CosineSimilarity)
        self.set_class_masks(num_classes, centers_per_class)

    def compute_loss(self, x: Tensor) -> LossDict:
        if x.ndim != 2 or len(x) != len(self.same_class_mask):
            raise ValueError(
                "centers must be a 2D tensor with num_classes * centers_per_class rows"
            )
        dtype = _common.accumulation_dtype(x.dtype)
        centers = _common.normalize(x, output_dtype=dtype)
        first, second = torch.where(self.same_class_mask)
        differences = centers[first] - centers[second]
        reg = torch.linalg.vector_norm(differences, dim=1)
        eps = _common.normalization_eps(_common.input_dtype(x))
        clipped = torch.linalg.vector_norm(x.detach().to(dtype), dim=1) <= eps
        deficit = torch.where(clipped, 1 - centers.square().sum(dim=1), 0)
        clipped_pairs = clipped[first] | clipped[second]
        squared = differences.square().sum(dim=1) + deficit[first] + deficit[second]
        positive = squared > 0
        adjusted = torch.sqrt(torch.where(positive, squared, 1))
        reg = torch.where(
            clipped_pairs,
            torch.where(positive, adjusted, 0),
            reg,
        )
        divisor = 2 * len(first)
        return {
            "loss": {
                "losses": reg.to(x.dtype),
                "indices": _common.arange_like(reg),
                "divisor": divisor,
            }
        }

    def set_class_masks(self, num_classes: int, centers_per_class: int) -> None:
        total_num_centers = num_classes * centers_per_class
        same_class_mask = torch.zeros(
            total_num_centers, total_num_centers, dtype=torch.bool
        )
        for i in range(num_classes):
            s, e = i * centers_per_class, (i + 1) * centers_per_class
            curr_block = torch.ones(centers_per_class, centers_per_class)
            curr_block = torch.triu(curr_block, diagonal=1)
            same_class_mask[s:e, s:e] = curr_block
        self.register_buffer("same_class_mask", same_class_mask, persistent=False)

    def default_distance(self) -> BaseDistance:
        return CosineSimilarity()

    def default_reducer(self) -> BaseReducer:
        return DivisorReducer()

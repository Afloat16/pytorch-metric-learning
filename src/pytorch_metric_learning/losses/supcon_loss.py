from typing import Unpack

import torch
from torch import Tensor

from ..distances import BaseDistance, CosineSimilarity
from ..reducers import AvgNonZeroReducer, BaseReducer
from ..types import LossDict, LossOptions, PairIndices
from ..utils import _common
from .generic_pair_loss import GenericPairLoss


class SupConLoss(GenericPairLoss):
    decomposes_by_anchor = True

    def __init__(
        self, temperature: float = 0.1, **options: Unpack[LossOptions]
    ) -> None:
        super().__init__(**options)
        self.temperature = temperature

    def pair_loss(self, mat: Tensor, pairs: PairIndices) -> LossDict:
        pos_mask, neg_mask = self.pair_masks(mat, pairs)
        result_dtype = mat.dtype
        mat = mat.to(_common.accumulation_dtype(mat.dtype))
        if not self.distance.is_inverted:
            mat = -mat
        keep = pos_mask | neg_mask
        shift, maximum = mat.masked_fill(~keep, -torch.inf).max(dim=1, keepdim=True)
        shift = torch.where(keep.any(dim=1, keepdim=True), shift, 0)
        mat = _common.shifted_division(mat, shift, self.temperature)
        mat = mat.scatter(1, maximum, 0)
        remaining = keep.scatter(1, maximum, False)
        denominator = torch.log1p(
            mat.masked_fill(~remaining, -torch.inf).exp().sum(dim=1, keepdim=True)
        )
        log_prob = mat - denominator
        positives = pos_mask.sum(dim=1)
        rows = torch.where(positives > 0)[0]
        mean_log_prob_pos = log_prob.masked_fill(~pos_mask, 0).sum(dim=1)[rows]
        mean_log_prob_pos = mean_log_prob_pos / positives[rows]
        return {
            "loss": {"losses": (-mean_log_prob_pos).to(result_dtype), "indices": rows}
        }

    def default_reducer(self) -> BaseReducer:
        return AvgNonZeroReducer()

    def default_distance(self) -> BaseDistance:
        return CosineSimilarity()

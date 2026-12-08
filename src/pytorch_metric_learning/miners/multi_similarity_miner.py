import torch
from torch import Tensor

from ..distances import BaseDistance, CosineSimilarity
from ..types import IndicesTuple, PairIndices
from ..utils import _common, indexing
from .base_miner import BaseMiner


class MultiSimilarityMiner(BaseMiner):
    supports_mat = True

    def __init__(
        self,
        epsilon: float = 0.1,
        *,
        distance: BaseDistance | None = None,
        tuples_per_anchor: int | None = None,
    ) -> None:
        super().__init__(distance=distance, tuples_per_anchor=tuples_per_anchor)
        self.epsilon = epsilon

    def mine(
        self,
        embeddings: Tensor,
        labels: Tensor,
        indices_tuple: IndicesTuple | None,
        ref_emb: Tensor | None,
        ref_labels: Tensor | None,
        *,
        mat: Tensor | None = None,
    ) -> IndicesTuple:
        mat = _common.resolve_matrix(self.distance, embeddings, ref_emb, mat)
        if mat.numel() == 0:
            return _common.empty_pairs(mat.device)
        pairs = indexing.convert_to_pairs(indices_tuple, labels, ref_labels)
        pos_mask, neg_mask = indexing._pair_masks(
            pairs, (mat.shape[0], mat.shape[1]), mat.device
        )
        high, low = _common.pos_inf(mat.dtype), _common.neg_inf(mat.dtype)
        if self.distance.is_inverted:
            hardest_pos = mat.masked_fill(~pos_mask, high).amin(dim=1, keepdim=True)
            hardest_neg = mat.masked_fill(~neg_mask, low).amax(dim=1, keepdim=True)
            keep_pos = mat - self.epsilon < hardest_neg
            keep_neg = mat + self.epsilon > hardest_pos
        else:
            hardest_pos = mat.masked_fill(~pos_mask, low).amax(dim=1, keepdim=True)
            hardest_neg = mat.masked_fill(~neg_mask, high).amin(dim=1, keepdim=True)
            keep_pos = mat + self.epsilon > hardest_neg
            keep_neg = mat - self.epsilon < hardest_pos
        a1, p = torch.where(pos_mask & keep_pos)
        a2, n = torch.where(neg_mask & keep_neg)
        return PairIndices(a1, p, a2, n)

    def default_distance(self) -> BaseDistance:
        return CosineSimilarity()

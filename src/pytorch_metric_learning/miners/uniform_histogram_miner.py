import torch
from torch import Tensor

from ..distances import BaseDistance
from ..types import IndicesTuple, PairIndices
from ..utils import _common, indexing
from .base_miner import BaseMiner


class UniformHistogramMiner(BaseMiner):
    supports_mat = True

    def __init__(
        self,
        num_bins: int = 100,
        pos_per_bin: int = 10,
        neg_per_bin: int = 10,
        *,
        distance: BaseDistance | None = None,
        tuples_per_anchor: int | None = None,
    ) -> None:
        super().__init__(distance=distance, tuples_per_anchor=tuples_per_anchor)
        self.num_bins = num_bins
        self.pos_per_bin = pos_per_bin
        self.neg_per_bin = neg_per_bin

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
        a1, p, a2, n = indexing.convert_to_pairs(indices_tuple, labels, ref_labels)
        if len(a1) > 0:
            a1, p = self.uniformly_distributed_pairs(
                mat[a1, p], a1, p, self.pos_per_bin
            )
        if len(a2) > 0:
            a2, n = self.uniformly_distributed_pairs(
                mat[a2, n], a2, n, self.neg_per_bin
            )
        return PairIndices(a1, p, a2, n)

    def uniformly_distributed_pairs(
        self, distances: Tensor, anchors: Tensor, others: Tensor, num_pairs: int
    ) -> tuple[Tensor, Tensor]:
        if num_pairs <= 0:
            raise ValueError("num_pairs must be positive")
        distances = distances.to(_common.accumulation_dtype(distances.dtype))
        low, high = distances.min(), distances.max()
        width = high - low
        width = torch.where(width == 0, torch.ones_like(width), width)
        bins = ((distances - low) / width * self.num_bins).long()
        bins = bins.clamp_(max=self.num_bins - 1)
        sorted_bins, order = torch.sort(bins, stable=True)
        _, counts = torch.unique_consecutive(sorted_bins, return_counts=True)
        starts = counts.cumsum(0) - counts
        draw_dtype = torch.float32 if distances.device.type == "mps" else torch.float64
        draws = torch.rand(
            len(counts), num_pairs, device=distances.device, dtype=draw_dtype
        )
        offsets = (draws * counts.unsqueeze(1)).long()
        chosen = order[(starts.unsqueeze(1) + offsets).flatten()]
        return anchors[chosen], others[chosen]

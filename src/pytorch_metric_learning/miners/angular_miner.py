import math

import torch
from torch import Tensor

from ..distances import BaseDistance, LpDistance
from ..types import IndicesTuple, TripletIndices
from ..utils import _common, indexing
from .base_miner import BaseMiner


class AngularMiner(BaseMiner):
    def __init__(
        self,
        alpha: float = 20,
        *,
        distance: BaseDistance | None = None,
        tuples_per_anchor: int | None = None,
    ) -> None:
        super().__init__(distance=distance, tuples_per_anchor=tuples_per_anchor)
        _common.check_distance_type(
            self, LpDistance, p=2, power=1, normalize_embeddings=True
        )
        self.alpha = alpha

    def mine(
        self,
        embeddings: Tensor,
        labels: Tensor,
        indices_tuple: IndicesTuple | None,
        ref_emb: Tensor | None,
        ref_labels: Tensor | None,
    ) -> IndicesTuple:
        anchor_idx, positive_idx, negative_idx = indexing.convert_to_triplets(
            indices_tuple, labels, ref_labels
        )
        reference, _ = _common.resolve_reference(
            embeddings, labels, ref_emb, ref_labels
        )
        query_rows, query_indices = torch.unique(anchor_idx, return_inverse=True)
        reference_rows, reference_indices = torch.unique(
            torch.cat((positive_idx, negative_idx)), return_inverse=True
        )
        positive_indices, negative_indices = reference_indices.chunk(2)
        queries = self.distance.normalize(embeddings[query_rows])
        references = self.distance.normalize(reference[reference_rows])
        keep = torch.empty_like(anchor_idx, dtype=torch.bool)
        for start in range(0, len(anchor_idx), 8192):
            rows = slice(start, start + 8192)
            anchors = queries[query_indices[rows]]
            positives = references[positive_indices[rows]]
            negatives = references[negative_indices[rows]]
            centers = (anchors + positives) / 2
            ap_dist = torch.linalg.vector_norm(anchors - positives, dim=1)
            nc_dist = torch.linalg.vector_norm(negatives - centers, dim=1)
            angles = torch.atan(ap_dist / (2 * nc_dist))
            keep[rows] = angles > math.radians(self.alpha)
        return TripletIndices(anchor_idx[keep], positive_idx[keep], negative_idx[keep])

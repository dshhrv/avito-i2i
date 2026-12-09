import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from functools import lru_cache
from src.models.candidates import CandidateIndex

class CosineBaseline:
    def __init__(self, k=10, fallback=True):
        self.k = k
        self.fallback = fallback
        self.index = CandidateIndex()

    def fit(self, history, catalog, cutoff):
        self.index.fit(history, catalog, cutoff)
        interactions = history.filter((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") < cutoff)).select("user_id", "item_id").unique().collect()
        self.item_ids, item_indices = np.unique(interactions["item_id"].to_numpy(), return_inverse=True)
        user_ids, user_indices = np.unique(interactions["user_id"].to_numpy(), return_inverse=True)
        self.matrix = csr_matrix((np.ones(len(interactions), dtype=np.float32), (item_indices, user_indices)), shape=(len(self.item_ids), len(user_ids)))
        self.norms = np.sqrt(self.matrix.getnnz(axis=1))
        self.transpose = self.matrix.T.tocsr()
        self.get_similar.cache_clear()
        return self

    @lru_cache(maxsize=64)
    def get_similar(self, anchor, group):
        idx = np.searchsorted(self.item_ids, anchor)
        if idx >= len(self.item_ids) or self.item_ids[idx] != anchor:
            return []
        similarities = self.matrix[idx] @ self.transpose
        indices = similarities.indices
        scores = similarities.data / (self.norms[idx] * self.norms[indices])
        order = np.argsort(-scores)
        return [int(self.item_ids[indices[i]]) for i in order if self.index.item_groups.get(int(self.item_ids[indices[i]])) == group]

    def predict(self, requests):
        predictions = []
        for row in requests.collect().iter_rows(named=True):
            group = self.index.get_group(row)
            ranked = self.get_similar(row["anchor_item_id"], group)
            predictions.append(self.index.filter(ranked, row, self.k, self.fallback))
        return predictions
import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix
from functools import lru_cache
from heapq import nlargest
from src.models.CatBoostRanker import CatBoostRanker
from src.models.AttentionCovisitation import AttentionCovisitation

class HybridCatBoostRanker(CatBoostRanker):
    def __init__(self, k=10, iterations=500, depth=6, learning_rate=0.05, n_negatives=100, attention_epochs=10, device="cpu"):
        super().__init__(k=k, iterations=iterations, depth=depth, learning_rate=learning_rate, n_negatives=n_negatives)
        self.features += ["cosine_score", "attention_score"]
        self.attention_epochs = attention_epochs
        self.device = device
        self.attention_model = None
        self.cosine_row = lru_cache(maxsize=64)(self.compute_cosine_row)

    def fit(self, history, catalog, cutoff):
        self.attention_model = None
        return super().fit(history, catalog, cutoff)

    def prepare_features(self, requests, cutoff):
        self.cosine_row.cache_clear()
        self.graph = None
        self.matrix = None
        self.transpose = None
        super().prepare_features(requests, cutoff)
        print("Building cosine matrix...", flush=True)
        interactions = self.history.filter((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") < cutoff)).select("user_id", "item_id").unique().collect()
        self.item_ids, item_indices = np.unique(interactions["item_id"].to_numpy(), return_inverse=True)
        user_ids, user_indices = np.unique(interactions["user_id"].to_numpy(), return_inverse=True)
        self.matrix = csr_matrix((np.ones(len(interactions), dtype=np.float32), (item_indices, user_indices)), shape=(len(self.item_ids), len(user_ids)))
        self.norms = np.sqrt(self.matrix.getnnz(axis=1)).astype(np.float32)
        self.transpose = self.matrix.T.tocsr()
        del interactions, item_indices, user_indices, user_ids
        if self.attention_model is None:
            print("Training attention...", flush=True)
            self.attention_model = AttentionCovisitation(k=100, window=10, max_hours=24, tau_hours=6, hidden_dim=32, epochs=self.attention_epochs, device=self.device)
            self.attention_model.fit(self.history, self.catalog, cutoff)
        print("Building attention graph...", flush=True)
        self.graph = self.attention_model.build_graph(cutoff, requests["anchor_item_id"].unique().to_list())
        self.attention_model.attention.cpu().eval()

    def compute_cosine_row(self, anchor):
        idx = np.searchsorted(self.item_ids, anchor)
        if idx >= len(self.item_ids) or self.item_ids[idx] != anchor:
            return {}
        similarities = self.matrix[idx] @ self.transpose
        indices = similarities.indices
        scores = similarities.data / (self.norms[idx] * self.norms[indices])
        return dict(zip(self.item_ids[indices].tolist(), scores.tolist()))

    @torch.no_grad()
    def get_attention_scores(self, row):
        ids, features = self.attention_model.get_candidates(row, self.graph)
        if len(ids) == 0:
            return {}
        context = torch.from_numpy(features.mean(axis=0))
        weights = self.attention_model.attention(context).numpy()
        scores = features @ weights
        return dict(zip(ids.tolist(), scores.tolist()))

    def sample_candidates(self, candidates, targets, cosine_scores, attention_scores):
        positives = [i for i in candidates if i in targets]
        negatives = [i for i in candidates if i not in targets]
        negative_set = set(negatives)
        n_hard = self.n_negatives // 4
        hard_cosine = nlargest(n_hard, (i for i in cosine_scores if i in negative_set), key=cosine_scores.get)
        hard_attention = nlargest(n_hard, (i for i in attention_scores if i in negative_set), key=attention_scores.get)
        hard = list(dict.fromkeys(hard_cosine + hard_attention))
        hard_set = set(hard)
        remaining = [i for i in negatives if i not in hard_set]
        n_random = min(self.n_negatives - len(hard), len(remaining))
        random_negatives = self.rng.choice(remaining, size=n_random, replace=False).tolist() if n_random else []
        return positives + hard + random_negatives

    def make_dataset(self, requests, training=False):
        rows = []
        for row in requests.iter_rows(named=True):
            anchor = row["anchor_item_id"]
            user = row["user_id"]
            timestamp = row["anchor_view_offset_us"]
            microcat, region, location = self.metadata.get(anchor, (None, None, None))
            group = (row.get("microcat_id", microcat), row.get("region_id", region))
            location = row.get("location_id", location)
            contacted = self.attention_model.contacts.get(user, {})
            candidates = [i for i in self.groups.get(group, []) if i != anchor and contacted.get(i, np.inf) >= timestamp]
            targets = set(row.get("targets", []))
            cosine_scores = self.cosine_row(anchor)
            attention_scores = self.get_attention_scores(row)
            if training:
                candidates = self.sample_candidates(candidates, targets, cosine_scores, attention_scores)
            rows.extend((row["request_id"], user, i, timestamp, location, cosine_scores.get(i, 0.0), attention_scores.get(i, 0.0), int(i in targets)) for i in candidates)
        data = pl.DataFrame(rows, schema={
            "request_id": requests.schema["request_id"],
            "user_id": self.user_stats.schema["user_id"],
            "item_id": self.items.schema["item_id"],
            "timestamp": pl.Int64,
            "anchor_location": self.items.schema["location_id"],
            "cosine_score": pl.Float32,
            "attention_score": pl.Float32,
            "target": pl.Int8
        }, orient="row")
        data = data.join(self.items, on="item_id").join(self.user_stats, on=["user_id", "item_id"], how="left")
        data = data.filter(pl.col("first_contact").is_null() | (pl.col("first_contact") >= pl.col("timestamp")))
        data = data.with_columns((pl.col("anchor_location") == pl.col("location_id")).fill_null(False).cast(pl.Int8).alias("same_location"), pl.col("user_views", "user_favorites").fill_null(0))
        return data.sort("request_id")
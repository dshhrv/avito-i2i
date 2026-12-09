import numpy as np
import polars as pl
from gensim.models import Word2Vec
from functools import lru_cache
from tempfile import TemporaryDirectory
from pathlib import Path
from src.models.candidates import CandidateIndex

class Item2Vec:
    def __init__(self, k=10, vector_size=64, window=5, epochs=10, min_count=2, negative=10, workers=4, fallback=True):
        self.k = k
        self.vector_size = vector_size
        self.window = window
        self.epochs = epochs
        self.min_count = min_count
        self.negative = negative
        self.workers = workers
        self.fallback = fallback
        self.index = CandidateIndex()

    def fit(self, history, catalog, cutoff):
        self.index.fit(history, catalog, cutoff)
        sessions = (
            history.filter((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") < cutoff))
            .select("user_id", "item_id", "event_time_offset_us")
            .sort(["user_id", "event_time_offset_us"])
            .with_columns(((pl.col("user_id") != pl.col("user_id").shift(1)) | (pl.col("event_time_offset_us").diff() > 30 * 60 * 10**6)).fill_null(True).cast(pl.UInt64).cum_sum().alias("session_id"))
            .group_by("session_id")
            .agg(pl.col("item_id").cast(pl.String).str.join(" ").alias("sentence"))
            .select("sentence")
        )
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "sessions.txt")
            sessions.sink_csv(path, include_header=False)
            self.wv = Word2Vec(corpus_file=path, vector_size=self.vector_size, window=self.window, min_count=self.min_count, epochs=self.epochs, sg=1, negative=self.negative, workers=self.workers, seed=42).wv
        self.wv.fill_norms()
        self.get_similar.cache_clear()
        self.get_group_indices.cache_clear()
        return self

    @lru_cache(maxsize=128)
    def get_group_indices(self, group):
        return np.array([self.wv.key_to_index[str(item)] for item in self.index.groups.get(group, []) if str(item) in self.wv], dtype=np.int32)

    @lru_cache(maxsize=64)
    def get_similar(self, anchor, group):
        if str(anchor) not in self.wv:
            return []
        indices = self.get_group_indices(group)
        if len(indices) == 0:
            return []
        anchor_vector = self.wv.get_vector(str(anchor), norm=True)
        scores = (self.wv.vectors[indices] @ anchor_vector) / self.wv.norms[indices]
        order = indices[np.argsort(-scores)]
        return [int(self.wv.index_to_key[i]) for i in order]

    def predict(self, requests):
        predictions = []
        for row in requests.collect().iter_rows(named=True):
            group = self.index.get_group(row)
            ranked = self.get_similar(row["anchor_item_id"], group)
            predictions.append(self.index.filter(ranked, row, self.k, self.fallback))
        return predictions
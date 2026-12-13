import gc
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch
from catboost import Pool
from tqdm.auto import tqdm

from src.models.CombinedCatBoost import PackedAttention, stable_requests
from src.models.MultiSourceCatBoost import MultiSourceCatBoost
from src.modules.download_data import download_data
from src.modules.global_split import global_temporal_split
from src.modules.make_validation import make_validation
from src.modules.make_submission import make_submission


class Solution(MultiSourceCatBoost):
    def load_attention(self, train_cutoff):
        if self.attention_model is not None:
            return
        self.attention_model = PackedAttention(k=100, window=10, max_hours=24, tau_hours=6, hidden_dim=32, epochs=self.attention_epochs, device='cuda' if torch.cuda.is_available() else 'cpu')
        self.attention_model.fit(self.history, self.catalog, train_cutoff)
        self.attention_model.attention.cpu().eval()
        self.attention_model.device = torch.device('cpu')
        self.attention_model.popular_items = {}
        self.attention_model.contacts = {}
        self.attention_model.item_groups = {}
        gc.collect()

    def fit(self, history, catalog, cutoff):
        self.history = history
        self.catalog = catalog
        self.cutoff = cutoff
        self.attention_model = None
        self.fitted = False
        past = history.filter(pl.col('event_time_offset_us') < cutoff)
        self.train_cutoff = past.select(pl.col('event_time_offset_us').quantile(0.8)).collect().item()
        requests, _ = stable_requests(make_validation(past.filter(pl.col('event_time_offset_us') >= self.train_cutoff), catalog))
        if requests.height > self.max_train_requests:
            requests = requests.sample(n=self.max_train_requests, seed=42).sort('request_id')
        requests = self.prepare_combined(requests, self.train_cutoff, generate=True)
        features, labels, groups = [], [], []
        for batch in tqdm(requests.iter_slices(self.batch_size), total=(requests.height + self.batch_size - 1) // self.batch_size, desc='Training features'):
            candidates = self.generate_candidates(batch)
            data = self.make_combined_dataset(batch, candidates)
            data = data.filter(pl.col('target').n_unique().over('request_id') > 1).sort('request_id')
            if data.height:
                features.append(data.select(self.features).to_numpy().astype(np.float32, copy=False))
                labels.append(data['target'].to_numpy())
                groups.append(data['request_id'].to_numpy().astype(np.int64))
        del data
        self.release_features()
        x = np.concatenate(features)
        y = np.concatenate(labels)
        group_ids = np.concatenate(groups)
        del features, labels, groups
        gc.collect()
        print('Training rows:', len(y), '| Groups:', len(np.unique(group_ids)), flush=True)
        pool = Pool(x, label=y, group_id=group_ids, feature_names=self.features)
        del x, y, group_ids
        self.model.fit(pool)
        del pool
        self.fitted = True
        gc.collect()
        return self

    def predict(self, requests):
        requests = requests.collect() if isinstance(requests, pl.LazyFrame) else requests
        if requests.is_empty():
            return []
        requests, positions = stable_requests(requests)
        requests = self.prepare_combined(requests, self.cutoff, generate=True)
        predictions = []
        for batch in tqdm(requests.iter_slices(self.batch_size), total=(requests.height + self.batch_size - 1) // self.batch_size, desc='Predicting'):
            candidates = self.generate_candidates(batch)
            data = self.make_combined_dataset(batch, candidates)
            if data.height:
                scores = self.model.predict(data.select(self.features).to_numpy().astype(np.float32, copy=False))
                ranked = (data.select('request_id', 'item_id', 'candidate_rank').with_columns(pl.Series('score', scores))
                          .sort(['request_id', 'score', 'candidate_rank'], descending=[False, True, False])
                          .group_by('request_id').agg(pl.col('item_id').head(self.k)))
                mapping = dict(ranked.iter_rows())
            else:
                mapping = {}
            predictions.extend(mapping.get(r, []) for r in batch['request_id'])
        self.release_features()
        ordered = [None] * len(positions)
        for position, prediction in zip(positions, predictions):
            ordered[position] = prediction
        return ordered


def main():
    os.chdir(Path(__file__).resolve().parent)
    download_data()
    history = pl.scan_parquet('data/history.parquet')
    catalog = pl.scan_parquet('data/catalog.parquet')
    requests = pl.scan_parquet('data/requests.parquet')
    _, _, cutoff = global_temporal_split(history)
    model = Solution(k=100, n_candidates=1000, iterations=200, depth=6, learning_rate=0.05, batch_size=64, task_type='CPU', max_train_requests=20000, attention_epochs=10, history_length=10, covisitation_history=5)
    model.fit(history, catalog, cutoff)
    make_submission(model, requests, Path.cwd())


if __name__ == '__main__':
    main()

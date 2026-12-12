import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit

from src.models.CombinedCatBoost import atomic_json, digest, file_sha, requests_sha
from src.models.PersonalizedCatBoost import PersonalizedCatBoost, lookup


@njit(cache=True, nogil=True)
def weighted_profile(indptr, indices, norms, tptr, tids, item_group, group, recent, decay, u_scores, u_touched, i_scores, i_touched):
    nu = 0
    ni = 0
    for j in range(len(recent)):
        h = recent[j]
        if h < 0 or norms[h] == 0 or decay[j] <= 0:
            continue
        w = decay[j] / norms[h]
        for p in range(indptr[h], indptr[h + 1]):
            u = indices[p]
            if u_scores[u] == 0:
                u_touched[nu] = u
                nu += 1
            u_scores[u] += w
    for q in range(nu):
        u = u_touched[q]
        for p in range(tptr[u], tptr[u + 1]):
            i = tids[p]
            if item_group[i] != group:
                continue
            if i_scores[i] == 0:
                i_touched[ni] = i
                ni += 1
            i_scores[i] += u_scores[u]
        u_scores[u] = 0
    result_ids = i_touched[:ni].copy()
    scores = np.empty(ni, dtype=np.float32)
    for j in range(ni):
        i = result_ids[j]
        scores[j] = i_scores[i] / norms[i]
        i_scores[i] = 0
    return result_ids, scores


class MultiSourceCatBoost(PersonalizedCatBoost):
    def __init__(self, retrieval_dir=None, old_feature_dir=None, **kwargs):
        super().__init__(**kwargs)
        self.retrieval_dir = Path(retrieval_dir) if retrieval_dir else None
        self.old_feature_dir = Path(old_feature_dir) if old_feature_dir else None
        self.half_life_hours = 24
        self.rrf_weights = (1.0, 1.0, 0.7, 0.5, 0.25)
        self.rrf_constant = 60
        self.workspace = self.transpose = self.item_group = self.group_codes = None
        self.reuse_validation = False

    def init_cache(self, requests, train_cutoff):
        model_dir = Path(__file__).resolve().parent
        sources = [model_dir / name for name in ['MultiSourceCatBoost.py', 'PersonalizedCatBoost.py', 'CombinedCatBoost.py', 'TwoStageCatBoost.py', 'CatBoostRanker.py', 'CosineSimilarity.py', 'candidates.py', 'AttentionCovisitation.py', 'PopularityBaseline.py']]
        sources.append(model_dir.parent / 'modules' / 'make_validation.py')
        assert self.attention_path is not None and self.attention_path.is_file()
        old = json.loads((self.attention_path.parent / 'ablation_manifest.json').read_text())
        assert old.get('data') == self.data_sha and old.get('attention_epochs') == self.attention_epochs
        manifest = dict(version=1, data=self.data_sha, cutoff=self.cutoff, train_cutoff=train_cutoff,
                        sources={p.name: file_sha(p) for p in sources}, train_requests_sha=requests_sha(requests),
                        n_candidates=self.n_candidates, max_train_requests=self.max_train_requests,
                        batch_size=self.batch_size, features=self.features, attention_epochs=self.attention_epochs,
                        attention_sha=file_sha(self.attention_path), history_length=self.history_length,
                        covisitation_history=self.covisitation_history, half_life_hours=self.half_life_hours,
                        rrf_weights=list(self.rrf_weights), rrf_constant=self.rrf_constant,
                        retrieval_strategy='multi_source_rrf')
        self.root = self.cache_dir / digest(manifest)[:16]
        self.root.mkdir(parents=True, exist_ok=True)
        self.input_root = None
        if self.cache_input is not None:
            for path in sorted(self.cache_input.rglob('multisource_manifest.json')):
                if json.loads(path.read_text()) == manifest:
                    self.input_root = path.parent
                    print('Using input cache:', self.input_root, flush=True)
                    break
        atomic_json(manifest, self.root / 'multisource_manifest.json')
        print('Multi-source cache:', self.root, flush=True)

    def prepare_combined(self, requests, cutoff, generate):
        requests = super().prepare_combined(requests, cutoff, generate)
        self.reuse_validation = not generate and self.old_feature_dir is not None
        if generate:
            index = self.generator.index
            self.transpose = self.matrix.T.tocsr()
            self.group_codes = {group: i for i, group in enumerate(index.groups)}
            self.item_group = np.fromiter((self.group_codes.get(index.item_groups.get(int(item)), -1) for item in self.item_ids), dtype=np.int32, count=len(self.item_ids))
            self.workspace = (np.zeros(self.matrix.shape[1], dtype=np.float32), np.empty(self.matrix.shape[1], dtype=np.int64), np.zeros(self.matrix.shape[0], dtype=np.float32), np.empty(self.matrix.shape[0], dtype=np.int64))
        return requests

    def recent_with_decay(self, row):
        items, times, events, _, _ = self.user_prefix(row['user_id'], row['anchor_view_offset_us'])
        recent, ages, seen = [], [], set()
        for j in range(len(items) - 1, -1, -1):
            if events[j] != 0:
                continue
            item = int(items[j])
            if item in seen:
                continue
            seen.add(item)
            recent.append(item)
            ages.append((row['anchor_view_offset_us'] - int(times[j])) / (3600 * 10**6))
            if len(recent) == self.history_length:
                break
        return recent, np.exp2(-np.asarray(ages, dtype=np.float64) / self.half_life_hours).astype(np.float32)

    def weighted_candidates(self, row, recent, decay):
        index = self.generator.index
        group = self.group_codes.get(index.get_group(row), -1)
        if not recent or group < 0:
            return []
        ids, scores = weighted_profile(self.matrix.indptr, self.matrix.indices, self.norms,
                                       self.transpose.indptr, self.transpose.indices, self.item_group,
                                       group, lookup(self.item_ids, recent), decay, *self.workspace)
        items = self.item_ids[ids]
        order = np.lexsort((items, -scores))
        return index.filter(items[order][scores[order] > 0].tolist(), row, self.n_candidates, False)

    @torch.no_grad()
    def attention_candidates(self, row):
        ids, features = self.attention_model.get_candidates(row, self.graph)
        if not len(ids):
            return []
        weights = self.attention_model.attention(torch.from_numpy(features.mean(axis=0))).numpy()
        scores = features @ weights
        order = np.lexsort((ids, -scores))
        return self.generator.index.filter(ids[order].tolist(), row, self.n_candidates, False)

    def generate_candidates(self, requests):
        anchors = super().generate_candidates(requests)
        index = self.generator.index
        results = []
        for row, anchor in zip(requests.iter_rows(named=True), anchors):
            recent, decay = self.recent_with_decay(row)
            weighted = self.weighted_candidates(row, recent, decay)
            attention = self.attention_candidates(row)
            repeat = index.filter(recent, row, self.n_candidates, False)
            popularity = index.filter([], row, self.n_candidates, True)
            scores = {}
            for items, weight in zip([anchor, weighted, attention, repeat, popularity], self.rrf_weights):
                for rank, item in enumerate(items, 1):
                    scores[item] = scores.get(item, 0.0) + weight / (self.rrf_constant + rank)
            ranked = sorted(scores, key=lambda item: (-scores[item], item))
            results.append(index.filter(ranked, row, self.n_candidates, True))
        return results

    def load_candidates(self, requests):
        self.raw_candidate_sha = None
        if 'targets' not in requests.columns:
            return None
        assert self.retrieval_dir is not None, 'Attach retrieval-ablation output'
        manifest = json.loads((self.retrieval_dir / 'retrieval_ablation_manifest.json').read_text())
        assert manifest['data'] == self.data_sha and manifest['cutoff'] == self.cutoff
        assert manifest['validation_sha'] == requests_sha(requests) and manifest['validation_rows'] == requests.height
        assert manifest['k'] == self.n_candidates and manifest['history_length'] == self.history_length and manifest['half_life_hours'] == self.half_life_hours
        assert manifest['attention_sha'] == file_sha(self.attention_path)
        b = manifest['batch_size']
        paths = [self.retrieval_dir / 'batches' / f'{i:05d}.parquet' for i in range((requests.height + b - 1) // b)]
        assert all(p.is_file() for p in paths), 'Missing retrieval batches'
        self.raw_candidate_sha = digest(['multi_source_rrf', [file_sha(p) for p in paths]])
        raw = pl.concat([pl.read_parquet(p, columns=['request_id', 'multi_source_rrf']).rename({'multi_source_rrf': 'candidates'}) for p in paths]).sort('request_id')
        assert raw['request_id'].to_list() == requests['request_id'].to_list()
        assert raw['candidates'].list.len().max() <= self.n_candidates
        print('Loaded multi-source candidates:', len(paths), '| Requests:', raw.height, flush=True)
        return raw

    def make_combined_dataset(self, requests, candidates):
        if not self.reuse_validation or requests.is_empty():
            return super().make_combined_dataset(requests, candidates)
        batch_id = int(requests['request_id'][0]) // self.batch_size
        old_path = self.old_feature_dir / f'{batch_id:05d}.parquet'
        if not old_path.is_file():
            return super().make_combined_dataset(requests, candidates)
        old = pl.read_parquet(old_path)
        desired = requests.select('request_id').with_columns(pl.Series('item_id', candidates, dtype=pl.List(self.items.schema['item_id'])))
        desired = desired.with_columns(pl.int_ranges(1, pl.col('item_id').list.len() + 1, dtype=pl.Int32).alias('candidate_rank')).explode(['item_id', 'candidate_rank']).drop_nulls('item_id')
        keys = ['request_id', 'item_id']
        reuse = old.drop('candidate_rank').join(desired, on=keys, how='inner')
        missing = desired.join(reuse.select(keys), on=keys, how='anti').sort(['request_id', 'candidate_rank'])
        if missing.height:
            mapping = dict(missing.group_by('request_id', maintain_order=True).agg('item_id').iter_rows())
            lists = [mapping.get(r, []) for r in requests['request_id']]
            fresh = super().make_combined_dataset(requests, lists).drop('candidate_rank').join(missing, on=keys, how='inner')
            data = pl.concat([reuse.select(old.columns), fresh.select(old.columns)], how='vertical_relaxed')
        else:
            data = reuse.select(old.columns)
        return data.sort(['request_id', 'candidate_rank'])

    def release_features(self):
        self.workspace = self.transpose = self.item_group = self.group_codes = None
        self.reuse_validation = False
        super().release_features()
        gc.collect()

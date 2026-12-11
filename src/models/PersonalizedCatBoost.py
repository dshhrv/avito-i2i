import gc
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from src.models.CombinedCatBoost import CombinedCatBoost, atomic_json, digest, file_sha, requests_sha


@njit(cache=True, nogil=True)
def common_count(indices, a, b, c, d):
    if b - a > d - c:
        a, b, c, d = c, d, a, b
    count = 0
    if (d - c) <= 8 * (b - a):
        while a < b and c < d:
            x, y = indices[a], indices[c]
            if x == y:
                count += 1
                a += 1
                c += 1
            elif x < y:
                a += 1
            else:
                c += 1
    else:
        for p in range(a, b):
            x = indices[p]
            lo, hi = c, d
            while lo < hi:
                mid = (lo + hi) // 2
                if indices[mid] < x:
                    lo = mid + 1
                else:
                    hi = mid
            c = lo
            if c == d:
                break
            if indices[c] == x:
                count += 1
                c += 1
    return count


@njit(cache=True, nogil=True)
def history_cosines(indptr, indices, norms, candidates, recent):
    result = np.zeros((len(candidates), 3), dtype=np.float32)
    n = len(recent)
    if n == 0:
        return result
    last5 = min(5, n)
    for i in range(len(candidates)):
        item = candidates[i]
        if item < 0 or norms[item] == 0:
            continue
        total = 0.0
        maximum = 0.0
        recent_total = 0.0
        for j in range(n):
            h = recent[j]
            if h < 0 or norms[h] == 0:
                continue
            if h == item:
                score = 1.0
            else:
                score = common_count(indices, indptr[item], indptr[item + 1], indptr[h], indptr[h + 1]) / (norms[item] * norms[h])
            total += score
            maximum = max(maximum, score)
            if j < last5:
                recent_total += score
        result[i, 0] = maximum
        result[i, 1] = total / n
        result[i, 2] = recent_total / last5
    return result


def lookup(sorted_ids, values):
    values = np.asarray(values, dtype=sorted_ids.dtype)
    result = np.searchsorted(sorted_ids, values).astype(np.int64)
    valid = result < len(sorted_ids)
    valid[valid] = sorted_ids[result[valid]] == values[valid]
    result[~valid] = -1
    return result


def recent_views(items, events, microcats, regions, microcat, region, limit, graph_limit):
    recent, graph_recent, seen = [], [], set()
    for i in range(len(items) - 1, -1, -1):
        if events[i] != 0:
            continue
        item = int(items[i])
        if item in seen:
            continue
        seen.add(item)
        recent.append(item)
        if len(graph_recent) < graph_limit and microcats[i] == microcat and regions[i] == region:
            graph_recent.append(item)
        if len(recent) == limit:
            break
    return np.asarray(recent, dtype=items.dtype), graph_recent


def temporal_features(candidates, items, times, events, timestamp):
    result = np.zeros((len(candidates), 5), dtype=np.float32)
    result[:, 1:3] = np.nan
    if len(candidates) == 0 or len(items) == 0:
        return result
    order = np.argsort(candidates, kind='stable')
    positions = lookup(candidates[order], items)
    matched = positions >= 0
    if not matched.any():
        return result
    positions = order[positions[matched]]
    times, events = times[matched], events[matched]
    viewed = events == 0
    favorited = events == 1
    last_view = np.full(len(candidates), -1, dtype=np.int64)
    last_favorite = np.full(len(candidates), -1, dtype=np.int64)
    np.maximum.at(last_view, positions[viewed], times[viewed])
    np.maximum.at(last_favorite, positions[favorited], times[favorited])
    recent = viewed & (times >= timestamp - 24 * 3600 * 10**6)
    np.add.at(result[:, 0], positions[recent], 1)
    has_view, has_favorite = last_view >= 0, last_favorite >= 0
    result[has_view, 1] = (timestamp - last_view[has_view]) / (3600 * 10**6)
    result[has_favorite, 2] = (timestamp - last_favorite[has_favorite]) / (3600 * 10**6)
    result[:, 3] = has_view
    result[:, 4] = has_favorite
    return result


class PersonalizedCatBoost(CombinedCatBoost):
    def __init__(self, k=100, n_candidates=1000, iterations=200, depth=6, learning_rate=0.05,
                 batch_size=64, task_type='CPU', max_train_requests=20000, attention_epochs=10,
                 cache_dir='personalized_cache', cache_input=None, candidate_dir=None, attention_path=None,
                 history_length=10, covisitation_history=5):
        super().__init__(k=k, n_candidates=n_candidates, iterations=iterations, depth=depth,
                         learning_rate=learning_rate, batch_size=batch_size, task_type=task_type,
                         max_train_requests=max_train_requests, attention_epochs=attention_epochs,
                         cache_dir=cache_dir, cache_input=cache_input, candidate_dir=candidate_dir,
                         attention_path=attention_path)
        self.history_length = history_length
        self.covisitation_history = covisitation_history
        if not 1 <= self.covisitation_history <= self.history_length:
            raise ValueError('Invalid history lengths')
        self.personal_features = ['cosine_max', 'cosine_mean', 'cosine_last_5', 'covisitation_max',
                                  'user_views_24h', 'time_since_last_view', 'time_since_last_favorite',
                                  'already_viewed', 'already_favorited']
        self.features += self.personal_features
        self.timeline = None
        self.user_ranges = None
        self.recent_by_request = None

    def init_cache(self, requests, train_cutoff):
        if self.attention_path is not None:
            if not self.attention_path.is_file():
                raise FileNotFoundError(self.attention_path)
            source = self.attention_path.parent / 'ablation_manifest.json'
            if not source.is_file():
                raise FileNotFoundError(source)
            old = json.loads(source.read_text())
            if old.get('data') != self.data_sha or old.get('attention_epochs') != self.attention_epochs:
                raise ValueError('Attention checkpoint manifest does not match data or configuration')
            expected_cutoff = self.history.select(pl.col('event_time_offset_us').quantile(0.8)).collect().item()
            if self.cutoff != expected_cutoff:
                raise ValueError('Attention checkpoint was trained using the original 80% temporal split')
        model_dir = Path(__file__).resolve().parent
        source_files = [Path(__file__)] + [model_dir / name for name in ['CombinedCatBoost.py', 'TwoStageCatBoost.py', 'CatBoostRanker.py', 'CosineSimilarity.py', 'candidates.py', 'AttentionCovisitation.py', 'PopularityBaseline.py']]
        source_files += [model_dir.parent / 'modules' / 'make_validation.py']
        manifest = dict(version=1, data=self.data_sha, cutoff=self.cutoff, train_cutoff=train_cutoff,
                        sources={p.name: file_sha(p) for p in source_files},
                        train_requests_sha=requests_sha(requests), n_candidates=self.n_candidates,
                        max_train_requests=self.max_train_requests, batch_size=self.batch_size,
                        features=self.features, attention_epochs=self.attention_epochs,
                        attention_sha=file_sha(self.attention_path) if self.attention_path else None,
                        history_length=self.history_length, covisitation_history=self.covisitation_history)
        self.root = self.cache_dir / digest(manifest)[:16]
        self.root.mkdir(parents=True, exist_ok=True)
        self.input_root = None
        if self.cache_input is not None:
            if not self.cache_input.exists():
                raise FileNotFoundError(self.cache_input)
            for path in self.cache_input.rglob('personalized_manifest.json'):
                if json.loads(path.read_text()) == manifest:
                    self.input_root = path.parent
                    print('Using input cache:', self.input_root, flush=True)
                    break
        atomic_json(manifest, self.root / 'personalized_manifest.json')
        print('Personalized cache:', self.root, flush=True)

    def build_timeline(self, requests):
        users = requests.select('user_id').unique().lazy()
        end = requests['anchor_view_offset_us'].max()
        print('Preparing user timelines...', flush=True)
        frame = (self.history.join(users, on='user_id', how='semi')
                 .filter((pl.col('event_time_offset_us') < end) & pl.col('event_type').is_in(['view', 'favorite']))
                 .select('user_id', 'item_id', pl.col('event_time_offset_us').cast(pl.Int64).alias('timestamp'),
                         (pl.col('event_type') == 'favorite').cast(pl.UInt8).alias('event'),
                         pl.col('microcat_id').cast(pl.Int64).fill_null(-1),
                         pl.col('region_id').cast(pl.Int64).fill_null(-1))
                 .drop_nulls(['user_id', 'item_id', 'timestamp'])
                 .sort(['user_id', 'timestamp', 'item_id', 'event']).collect())
        user_ids = frame['user_id'].to_numpy()
        self.timeline = tuple(frame[c].to_numpy() for c in ['item_id', 'timestamp', 'event', 'microcat_id', 'region_id'])
        if len(user_ids):
            starts = np.r_[0, np.flatnonzero(user_ids[1:] != user_ids[:-1]) + 1, len(user_ids)]
            self.user_ranges = {user_ids[s]: (int(s), int(e)) for s, e in zip(starts[:-1], starts[1:])}
        else:
            self.user_ranges = {}
        print('Timeline events:', frame.height, '| Users:', len(self.user_ranges), flush=True)
        del frame, user_ids

    def user_prefix(self, user, timestamp):
        start, end = self.user_ranges.get(user, (0, 0))
        stop = start + np.searchsorted(self.timeline[1][start:end], timestamp, side='left')
        return tuple(a[start:stop] for a in self.timeline)

    def prepare_recent(self, requests):
        anchors = set(requests['anchor_item_id'].drop_nulls().to_list())
        self.recent_by_request = {}
        for row in requests.iter_rows(named=True):
            items, _, events, microcats, regions = self.user_prefix(row['user_id'], row['anchor_view_offset_us'])
            microcat = row['microcat_id'] if row['microcat_id'] is not None else -1
            region = row['region_id'] if row['region_id'] is not None else -1
            recent, graph_recent = recent_views(items, events, microcats, regions, microcat, region,
                                                self.history_length, self.covisitation_history)
            self.recent_by_request[row['request_id']] = (lookup(self.item_ids, recent), graph_recent)
            anchors.update(graph_recent)
        print('Attention graph anchors:', len(anchors), flush=True)
        return sorted(anchors)

    def prepare_combined(self, requests, cutoff, generate):
        print('Preparing base features...', flush=True)
        self.prepare_features(requests, cutoff)
        requests = self.prepare_requests(requests).sort('request_id')
        if generate:
            self.prepare_generator(cutoff)
            self.item_ids = self.generator.item_ids
            self.matrix = self.generator.matrix
            self.matrix.sort_indices()
            self.norms = self.generator.norms.astype(np.float32)
        else:
            self.build_cosine(cutoff)
        self.build_timeline(requests)
        anchors = self.prepare_recent(requests)
        self.load_attention(self.train_cutoff)
        contacts = defaultdict(dict)
        for user, item, timestamp in self.user_stats.filter(pl.col('first_contact').is_not_null()).select('user_id', 'item_id', 'first_contact').iter_rows():
            contacts[user][item] = timestamp
        self.attention_model.contacts = contacts
        self.attention_model.item_groups = {}
        print('Building attention graph...', flush=True)
        self.graph = self.attention_model.build_graph(cutoff, anchors)
        print('Personalized features ready', flush=True)
        return requests

    def history_covisitation(self, row, candidates, recent):
        scores = np.zeros(len(candidates), dtype=np.float32)
        if not len(candidates):
            return scores
        order = np.argsort(candidates, kind='stable')
        sorted_ids = candidates[order]
        for anchor in recent:
            value = self.graph.get((anchor, row['microcat_id'], row['region_id']))
            if value is None:
                continue
            ids, features = value
            positions = lookup(sorted_ids, ids)
            valid = positions >= 0
            np.maximum.at(scores, order[positions[valid]], features[valid].sum(axis=1))
        return scores

    def personalized_scores(self, row, candidates):
        candidates = np.asarray(candidates, dtype=self.item_ids.dtype)
        recent, graph_recent = self.recent_by_request[row['request_id']]
        cosines = history_cosines(self.matrix.indptr, self.matrix.indices, self.norms,
                                  lookup(self.item_ids, candidates), recent)
        covisitation = self.history_covisitation(row, candidates, graph_recent)
        items, times, events, _, _ = self.user_prefix(row['user_id'], row['anchor_view_offset_us'])
        temporal = temporal_features(candidates, items, times, events, row['anchor_view_offset_us'])
        return np.column_stack((cosines, covisitation, temporal))

    def make_combined_dataset(self, requests, candidates):
        columns = {f: [] for f in ['cosine_score', 'attention_score'] + self.personal_features}
        for row, items in zip(requests.iter_rows(named=True), candidates):
            columns['cosine_score'].append(self.candidate_cosine(row['anchor_item_id'], items).tolist())
            columns['attention_score'].append(self.attention_scores(row, items))
            personal = self.personalized_scores(row, items)
            for i, feature in enumerate(self.personal_features):
                columns[feature].append(personal[:, i].tolist())
        pairs = requests.select('request_id').with_columns(
            pl.Series('item_id', candidates, dtype=pl.List(self.items.schema['item_id'])),
            *[pl.Series(f, values, dtype=pl.List(pl.Float32)) for f, values in columns.items()]
        ).explode(['item_id'] + list(columns)).drop_nulls('item_id')
        labeled = 'targets' in requests.columns
        data = self.make_dataset(requests, candidates, training=labeled).join(pairs, on=['request_id', 'item_id'], how='inner')
        if not labeled:
            data = data.with_columns(pl.lit(None, dtype=pl.Int8).alias('target'))
        data = data.join(requests.select('request_id', 'anchor_item_id'), on='request_id', how='left')
        return data.select(['request_id', 'user_id', 'anchor_item_id', 'timestamp', 'item_id', 'target'] + self.features).sort(['request_id', 'candidate_rank'])

    def release_features(self):
        self.timeline = self.user_ranges = self.recent_by_request = None
        super().release_features()
        gc.collect()

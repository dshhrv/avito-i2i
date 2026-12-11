import gc
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
from catboost import CatBoostRanker as Ranker, Pool
from scipy.sparse import csr_matrix
from tqdm.auto import tqdm

from src.models.AttentionCovisitation import AttentionCovisitation
from src.models.TwoStageCatBoost import TwoStageCatBoost
from src.modules.make_validation import make_validation
from src.modules.metrics import ndcg, recall


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(',', ':')).encode()).hexdigest()


def requests_sha(requests):
    return hashlib.sha256(json.dumps(requests.rows(), default=str, separators=(',', ':')).encode()).hexdigest()


def stable_requests(requests):
    order = requests.with_row_index('_position')
    keys = [c for c in ['user_id', 'microcat_id', 'region_id', 'anchor_view_offset_us', 'anchor_item_id'] if c in order.columns]
    order = order.sort(keys + ['_position'])
    positions = order['_position'].to_list()
    requests = order.drop('_position')
    if 'request_id' in requests.columns:
        requests = requests.drop('request_id')
    if 'targets' in requests.columns:
        requests = requests.with_columns(pl.col('targets').list.sort())
    return requests.with_row_index('request_id'), positions


def atomic_parquet(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    data.write_parquet(tmp, compression='zstd')
    os.replace(tmp, path)


def atomic_json(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, default=str))
    os.replace(tmp, path)


class PackedAttention(AttentionCovisitation):
    def build_graph(self, cutoff, anchor_ids):
        events = (
            self.history.filter((pl.col('event_time_offset_us') < cutoff) & pl.col('event_type').is_in(self.channels))
            .select('user_id', 'item_id', 'microcat_id', 'region_id', 'event_type', pl.col('event_time_offset_us').cast(pl.Int64))
            .sort(['user_id', 'microcat_id', 'region_id', 'event_time_offset_us']).collect()
        )
        keys = ['anchor', 'microcat_id', 'region_id']
        parts = []
        for step in range(1, self.window + 1):
            pairs = events.select(
                pl.col('item_id').alias('anchor'), pl.col('item_id').shift(-step).alias('item_id'),
                'microcat_id', 'region_id', 'event_type', pl.col('event_type').shift(-step).alias('next_event'),
                (pl.col('event_time_offset_us').shift(-step) - pl.col('event_time_offset_us')).alias('dt'),
                pl.all_horizontal([pl.col(c) == pl.col(c).shift(-step) for c in ['user_id', 'microcat_id', 'region_id']]).alias('valid')
            ).filter(
                pl.col('valid') & pl.col('anchor').is_in(anchor_ids) & (pl.col('event_type') == 'view')
                & (pl.col('anchor') != pl.col('item_id')) & (pl.col('dt') > 0) & (pl.col('dt') <= self.max_dt)
            ).with_columns((-pl.col('dt') / self.tau).exp().cast(pl.Float32).alias('decay'))
            parts.append(pairs.group_by(keys + ['item_id']).agg([
                pl.when(pl.col('next_event') == e).then(pl.col('decay')).otherwise(0.0).sum().alias(e) for e in self.channels
            ]))
            print(f'Co-visitation: {step}/{self.window}', flush=True)
        del events, pairs
        print('Aggregating co-visitation edges...', flush=True)
        graph = pl.concat(parts).group_by(keys + ['item_id']).agg(pl.col(self.channels).sum())
        del parts
        print('Filtering catalog:', graph.height, flush=True)
        graph = graph.join(self.catalog.select('item_id', 'microcat_id', 'region_id').collect(), on=['item_id', 'microcat_id', 'region_id'], how='semi')
        print('Selecting top neighbors:', graph.height, flush=True)
        graph = graph.filter(pl.any_horizontal([
            (pl.col(c) > 0) & (pl.col(c).rank('ordinal', descending=True).over(keys) <= self.top_neighbors) for c in self.channels
        ])).sort(keys)
        print('Packing graph:', graph.height, flush=True)
        if graph.is_empty():
            return {}
        a, m, r = [graph[c].to_numpy() for c in keys]
        ids = graph['item_id'].to_numpy()
        features = np.log1p(graph.select(self.channels).to_numpy()).astype(np.float32)
        starts = np.r_[0, np.flatnonzero((a[1:] != a[:-1]) | (m[1:] != m[:-1]) | (r[1:] != r[:-1])) + 1, len(ids)]
        result = {(int(a[s]), int(m[s]), int(r[s])): (ids[s:e], features[s:e]) for s, e in zip(starts[:-1], starts[1:])}
        print('Graph ready:', len(result), flush=True)
        return result


class CombinedCatBoost(TwoStageCatBoost):
    def __init__(self, k=100, n_candidates=1000, iterations=200, depth=6, learning_rate=0.05,
                 batch_size=64, task_type='CPU', max_train_requests=20000, attention_epochs=10,
                 cache_dir='combined_cache', cache_input=None, candidate_dir=None, attention_path=None):
        super().__init__(k=k, n_candidates=n_candidates, iterations=iterations, depth=depth,
                         learning_rate=learning_rate, batch_size=batch_size, task_type=task_type,
                         max_train_requests=max_train_requests, use_rank=True)
        self.features += ['cosine_score', 'attention_score']
        self.cache_dir = Path(cache_dir)
        self.cache_input = Path(cache_input) if cache_input else None
        self.candidate_dir = Path(candidate_dir) if candidate_dir else None
        self.attention_path = Path(attention_path) if attention_path else None
        self.attention_epochs = attention_epochs
        self.ranker_params = dict(iterations=iterations, depth=depth, learning_rate=learning_rate,
                                  loss_function='YetiRank', eval_metric='NDCG:top=10', random_seed=42,
                                  verbose=100, thread_count=-1, task_type=task_type, allow_writing_files=False)
        self.model = Ranker(**self.ranker_params)
        self.attention_model = None
        self.graph = self.matrix = self.item_ids = self.norms = None
        self.root = self.input_root = None
        self.ranker_id = digest(self.ranker_params)[:16]
        self.fitted = False
        self.train_path = None
        self.validation_dir = None
        self.raw_candidate_sha = None
        if self.k <= 0 or self.k > self.n_candidates or self.batch_size <= 0 or self.max_train_requests <= 0:
            raise ValueError('Invalid candidate, batch or training limit')

    def data_signature(self, history, catalog):
        paths = ['data/history.parquet', 'data/catalog.parquet']
        if all(Path(p).is_file() for p in paths):
            return {p: file_sha(p) for p in paths}
        return {name: hashlib.sha256(frame.serialize()).hexdigest() for name, frame in [('history', history), ('catalog', catalog)]}

    def cached(self, relative):
        local = self.root / relative
        if local.is_file():
            return local
        if self.input_root is not None and (self.input_root / relative).is_file():
            return self.input_root / relative
        return None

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
        source_files = [Path(__file__)]
        model_dir = Path(__file__).resolve().parent
        source_files += [model_dir / name for name in ['TwoStageCatBoost.py', 'CatBoostRanker.py', 'CosineSimilarity.py', 'candidates.py', 'AttentionCovisitation.py', 'PopularityBaseline.py']]
        source_files += [model_dir.parent / 'modules' / 'make_validation.py']
        manifest = dict(version=1, data=self.data_sha, cutoff=self.cutoff, train_cutoff=train_cutoff,
                        sources={p.name: file_sha(p) for p in source_files},
                        train_requests_sha=requests_sha(requests), n_candidates=self.n_candidates,
                        max_train_requests=self.max_train_requests, batch_size=self.batch_size,
                        features=self.features, attention_epochs=self.attention_epochs,
                        attention_sha=file_sha(self.attention_path) if self.attention_path else None)
        self.root = self.cache_dir / digest(manifest)[:16]
        self.root.mkdir(parents=True, exist_ok=True)
        self.input_root = None
        if self.cache_input is not None:
            if not self.cache_input.exists():
                raise FileNotFoundError(self.cache_input)
            for path in self.cache_input.rglob('combined_manifest.json'):
                if json.loads(path.read_text()) == manifest:
                    self.input_root = path.parent
                    print('Using input cache:', self.input_root, flush=True)
                    break
        atomic_json(manifest, self.root / 'combined_manifest.json')
        print('Combined cache:', self.root, flush=True)

    def load_attention(self, train_cutoff):
        if self.attention_model is not None:
            return
        self.attention_model = PackedAttention(k=100, window=10, max_hours=24, tau_hours=6, hidden_dim=32,
                                               epochs=self.attention_epochs, device='cpu')
        path = self.attention_path or self.cached('attention.pt')
        if path is not None:
            self.attention_model.attention.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            print('Loaded attention:', path, flush=True)
        else:
            print('Training attention...', flush=True)
            self.attention_model.fit(self.history, self.catalog, train_cutoff)
        self.attention_model.history = self.history
        self.attention_model.catalog = self.catalog
        self.attention_model.attention.cpu().eval()
        path = self.root / 'attention.pt'
        if not path.exists():
            tmp = path.with_suffix('.pt.tmp')
            torch.save(self.attention_model.attention.state_dict(), tmp)
            os.replace(tmp, path)
        self.attention_model.popular_items = {}
        self.attention_model.contacts = {}
        self.attention_model.item_groups = {}

    def build_cosine(self, cutoff):
        print('Building cosine matrix...', flush=True)
        interactions = self.history.filter((pl.col('event_type') == 'view') & (pl.col('event_time_offset_us') < cutoff)).select('user_id', 'item_id').unique().collect()
        self.item_ids, item_indices = np.unique(interactions['item_id'].to_numpy(), return_inverse=True)
        user_ids, user_indices = np.unique(interactions['user_id'].to_numpy(), return_inverse=True)
        self.matrix = csr_matrix((np.ones(len(interactions), dtype=np.float32), (item_indices, user_indices)), shape=(len(self.item_ids), len(user_ids)))
        self.matrix.sort_indices()
        self.norms = np.sqrt(self.matrix.getnnz(axis=1)).astype(np.float32)
        print('Cosine matrix ready:', self.matrix.shape, flush=True)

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
        self.load_attention(self.train_cutoff)
        contacts = defaultdict(dict)
        for user, item, timestamp in self.user_stats.filter(pl.col('first_contact').is_not_null()).select('user_id', 'item_id', 'first_contact').iter_rows():
            contacts[user][item] = timestamp
        self.attention_model.contacts = contacts
        self.attention_model.item_groups = {}
        print('Building attention graph...', flush=True)
        self.graph = self.attention_model.build_graph(cutoff, requests['anchor_item_id'].unique().to_list())
        print('Combined features ready', flush=True)
        return requests

    def release_features(self):
        if self.generator is not None:
            self.generator.get_similar.cache_clear()
        self.generator = None
        self.graph = self.matrix = self.item_ids = self.norms = None
        self.items = self.groups = self.metadata = self.user_stats = None
        if self.attention_model is not None:
            self.attention_model.contacts = {}
            self.attention_model.item_groups = {}
        gc.collect()

    def candidate_cosine(self, anchor, candidates):
        scores = np.zeros(len(candidates), dtype=np.float32)
        if not len(candidates):
            return scores
        idx = np.searchsorted(self.item_ids, anchor)
        if idx >= len(self.item_ids) or self.item_ids[idx] != anchor:
            return scores
        values = np.asarray(candidates, dtype=self.item_ids.dtype)
        indices = np.searchsorted(self.item_ids, values)
        mask = indices < len(self.item_ids)
        mask[mask] = self.item_ids[indices[mask]] == values[mask]
        selected = indices[mask]
        if len(selected):
            anchor_users = self.matrix.indices[self.matrix.indptr[idx]:self.matrix.indptr[idx + 1]]
            rows = self.matrix[selected]
            positions = np.searchsorted(anchor_users, rows.indices)
            hits = positions < len(anchor_users)
            hits[hits] = anchor_users[positions[hits]] == rows.indices[hits]
            prefix = np.empty(len(hits) + 1, dtype=np.int64)
            prefix[0] = 0
            np.cumsum(hits, dtype=np.int64, out=prefix[1:])
            dots = prefix[rows.indptr[1:]] - prefix[rows.indptr[:-1]]
            scores[mask] = dots / (self.norms[idx] * self.norms[selected])
        return scores

    @torch.no_grad()
    def attention_scores(self, row, candidates):
        ids, features = self.attention_model.get_candidates(row, self.graph)
        if not len(ids):
            return [0.0] * len(candidates)
        context = torch.from_numpy(features.mean(axis=0))
        weights = self.attention_model.attention(context).numpy()
        scores = dict(zip(ids.tolist(), (features @ weights).tolist()))
        return [scores.get(item, 0.0) for item in candidates]

    def make_combined_dataset(self, requests, candidates):
        cosines, attentions = [], []
        for row, items in zip(requests.iter_rows(named=True), candidates):
            cosines.append(self.candidate_cosine(row['anchor_item_id'], items).tolist())
            attentions.append(self.attention_scores(row, items))
        pairs = requests.select('request_id').with_columns(
            pl.Series('item_id', candidates, dtype=pl.List(self.items.schema['item_id'])),
            pl.Series('cosine_score', cosines, dtype=pl.List(pl.Float32)),
            pl.Series('attention_score', attentions, dtype=pl.List(pl.Float32))
        ).explode(['item_id', 'cosine_score', 'attention_score']).drop_nulls('item_id')
        labeled = 'targets' in requests.columns
        data = self.make_dataset(requests, candidates, training=labeled).join(pairs, on=['request_id', 'item_id'], how='inner')
        if not labeled:
            data = data.with_columns(pl.lit(None, dtype=pl.Int8).alias('target'))
        data = data.join(requests.select('request_id', 'anchor_item_id'), on='request_id', how='left')
        return data.select(['request_id', 'user_id', 'anchor_item_id', 'timestamp', 'item_id', 'target'] + self.features).sort(['request_id', 'candidate_rank'])

    def fit(self, history, catalog, cutoff):
        self.fitted = False
        self.attention_model = None
        self.history = history.lazy() if isinstance(history, pl.DataFrame) else history
        self.catalog = catalog.lazy() if isinstance(catalog, pl.DataFrame) else catalog
        self.cutoff = cutoff
        print('Checking data fingerprint...', flush=True)
        self.data_sha = self.data_signature(self.history, self.catalog)
        past = self.history.filter(pl.col('event_time_offset_us') < cutoff)
        self.train_cutoff = past.select(pl.col('event_time_offset_us').quantile(0.8)).collect().item()
        rank_history = past.filter(pl.col('event_time_offset_us') >= self.train_cutoff)
        requests, _ = stable_requests(make_validation(rank_history, self.catalog))
        if requests.height > self.max_train_requests:
            requests = requests.sample(n=self.max_train_requests, seed=42).sort('request_id')
        if requests.is_empty():
            raise ValueError('No training requests')
        if self.candidate_dir is not None:
            self.check_candidate_manifest()
        self.init_cache(requests, self.train_cutoff)
        model_relative = Path('rankers') / f'{self.ranker_id}.cbm'
        self.train_path = self.cached('train.parquet')
        model_path = self.cached(model_relative)
        if model_path is not None:
            self.model.load_model(str(model_path))
            if list(self.model.feature_names_) != self.features:
                raise ValueError('Cached ranker feature mismatch')
            self.fitted = True
            print('Loaded ranker:', model_path, flush=True)
            return self
        if self.train_path is None:
            count = (requests.height + self.batch_size - 1) // self.batch_size
            relatives = [Path('train') / f'{i:05d}.parquet' for i in range(count)]
            if not all(self.cached(p) for p in relatives):
                prepared = self.prepare_combined(requests, self.train_cutoff, generate=True)
                for i, batch in enumerate(tqdm(prepared.iter_slices(self.batch_size), total=count, desc='Training features')):
                    relative = relatives[i]
                    if self.cached(relative) is not None:
                        continue
                    candidates = self.generate_candidates(batch)
                    data = self.make_combined_dataset(batch, candidates)
                    atomic_parquet(data, self.root / relative)
                    if i % 10 == 0 or i + 1 == count:
                        print(f'Train: {i + 1}/{count}', flush=True)
                self.release_features()
            paths = [self.cached(p) for p in relatives]
            print('Consolidating training features...', flush=True)
            self.train_path = self.root / 'train.parquet'
            tmp = self.train_path.with_suffix('.parquet.tmp')
            pl.scan_parquet(paths).sink_parquet(tmp, compression='zstd')
            os.replace(tmp, self.train_path)
            for relative in relatives:
                (self.root / relative).unlink(missing_ok=True)
        print('Training table:', self.train_path, flush=True)
        if model_path is None:
            train = (pl.scan_parquet(self.train_path).select(['request_id', 'target'] + self.features)
                     .filter(pl.col('target').n_unique().over('request_id') > 1).sort('request_id').collect())
            if train.is_empty():
                raise ValueError('No training groups with positive and negative candidates')
            print('Training rows:', train.height, '| Groups:', train['request_id'].n_unique(), flush=True)
            pool = Pool(train.select(self.features).to_numpy().astype(np.float32, copy=False), label=train['target'].to_numpy(),
                        group_id=train['request_id'].to_numpy().astype(np.int64), feature_names=self.features)
            del train
            self.model.fit(pool)
            del pool
            model_path = self.root / model_relative
            model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = model_path.with_suffix('.cbm.tmp')
            self.model.save_model(str(tmp), format='cbm')
            os.replace(tmp, model_path)
            print('Saved ranker:', model_path, flush=True)
        else:
            self.model.load_model(str(model_path))
            print('Loaded ranker:', model_path, flush=True)
        if list(self.model.feature_names_) != self.features:
            raise ValueError('Ranker feature mismatch')
        self.fitted = True
        gc.collect()
        return self

    def check_candidate_manifest(self):
        manifest_path = self.candidate_dir.parent / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('data') != self.data_sha or manifest.get('cutoff') != self.cutoff:
            raise ValueError('Candidate manifest does not match data or temporal split')
        if self.candidate_dir.name != f'candidates_{self.n_candidates}':
            raise ValueError('Candidate limit does not match the requested limit')
        batch_size = manifest['batch_size']
        count = (manifest['validation_rows'] + batch_size - 1) // batch_size
        paths = [self.candidate_dir / f'{i:05d}.parquet' for i in range(count)]
        if not all(p.is_file() for p in paths):
            raise FileNotFoundError('Missing candidate batches')
        return manifest, paths

    def load_candidates(self, requests):
        self.raw_candidate_sha = None
        if self.candidate_dir is None or 'targets' not in requests.columns:
            return None
        manifest, paths = self.check_candidate_manifest()
        if manifest.get('validation_sha') != requests_sha(requests) or manifest.get('validation_rows') != requests.height:
            raise ValueError('Candidate manifest does not match the validation requests')
        self.raw_candidate_sha = digest([file_sha(p) for p in paths])
        count = len(paths)
        raw = pl.concat([pl.read_parquet(p) for p in paths]).sort('request_id')
        if raw['request_id'].to_list() != requests['request_id'].to_list() or raw['candidates'].list.len().max() > self.n_candidates:
            raise ValueError('Candidate requests or limits do not match')
        print('Loaded candidate batches:', count, '| Requests:', raw.height, flush=True)
        return raw

    def predict(self, requests):
        if not self.fitted:
            raise RuntimeError('Call fit first')
        requests = requests.collect() if isinstance(requests, pl.LazyFrame) else requests
        if requests.is_empty():
            return []
        requests, positions = stable_requests(requests)
        raw = self.load_candidates(requests)
        candidate_sha = self.raw_candidate_sha
        relative_dir = Path('validation' if 'targets' in requests.columns else 'test') / digest([requests_sha(requests), candidate_sha])[:16]
        self.validation_dir = self.root / relative_dir
        count = (requests.height + self.batch_size - 1) // self.batch_size
        feature_paths = [relative_dir / 'features' / f'{i:05d}.parquet' for i in range(count)]
        if not all(self.cached(p) for p in feature_paths):
            prepared = self.prepare_combined(requests, self.cutoff, generate=raw is None)
            for i, batch in enumerate(tqdm(prepared.iter_slices(self.batch_size), total=count, desc='Validation features')):
                relative = feature_paths[i]
                if self.cached(relative) is not None:
                    continue
                candidates = self.generate_candidates(batch) if raw is None else raw['candidates'].slice(i * self.batch_size, batch.height).to_list()
                data = self.make_combined_dataset(batch, candidates)
                atomic_parquet(data, self.root / relative)
                if i % 10 == 0 or i + 1 == count:
                    print(f'Features: {i + 1}/{count}', flush=True)
            self.release_features()
        else:
            print('Loaded validation features', flush=True)
        predictions = []
        score_dir = relative_dir / 'predictions' / f'{self.ranker_id}_top{self.k}'
        for i, batch in enumerate(tqdm(requests.iter_slices(self.batch_size), total=count, desc='Reranking')):
            relative = score_dir / f'{i:05d}.parquet'
            path = self.cached(relative)
            if path is not None:
                output = pl.read_parquet(path)
            else:
                data = pl.read_parquet(self.cached(feature_paths[i]))
                scores = self.model.predict(data.select(self.features).to_numpy().astype(np.float32, copy=False)) if data.height else np.empty(0, dtype=np.float64)
                ranked = (data.select('request_id', 'item_id', 'candidate_rank').with_columns(pl.Series('score', scores, dtype=pl.Float64))
                          .sort(['request_id', 'score', 'candidate_rank'], descending=[False, True, False])
                          .group_by('request_id').agg(pl.col('item_id').head(self.k)))
                mapping = dict(ranked.iter_rows())
                output = batch.select('request_id').with_columns(pl.Series('predictions', [mapping.get(r, []) for r in batch['request_id']], dtype=pl.List(data.schema['item_id'])))
                atomic_parquet(output, self.root / relative)
            if output['request_id'].to_list() != batch['request_id'].to_list():
                raise ValueError('Prediction cache does not match the requests')
            predictions.extend(output['predictions'].to_list())
        if 'targets' in requests.columns:
            targets = requests['targets'].to_list()
            metrics = {'NDCG@10': float(np.mean([ndcg(p, t, 10) for p, t in zip(predictions, targets)])),
                       'Recall@100': float(np.mean([recall(p, t, 100) for p, t in zip(predictions, targets)]))}
            atomic_json(metrics, self.root / score_dir / 'results.json')
            self.feature_importance().write_csv(self.root / score_dir / 'importance.csv')
            print(metrics, flush=True)
        ordered = [None] * requests.height
        for position, prediction in zip(positions, predictions):
            ordered[position] = prediction
        return ordered

    def feature_importance(self):
        return pl.DataFrame({'feature': self.features, 'importance': self.model.get_feature_importance(type='PredictionValuesChange')}).sort('importance', descending=True)

import argparse
import gc
import os
from collections import defaultdict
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
from src.modules.make_validation import DAY, make_legacy_validation, make_validation
from src.modules.make_submission import make_submission
from src.modules.metrics import ndcg, recall

INFERENCE_BATCH = 32

def fused_lists(ids, scores, ranks, alphas, limit=100):
    if not len(ids):
        return {a: [] for a in alphas}, []
    order = np.lexsort((ids, ranks))
    ids, scores = ids[order], scores[order]
    retrieval_rank = np.arange(1, len(ids) + 1)
    cat_order = np.lexsort((ids, retrieval_rank, -scores))
    cat_rank = np.empty(len(ids), dtype=np.int64)
    cat_rank[cat_order] = np.arange(1, len(ids) + 1)
    result = {}
    for a in alphas:
        fused = a / (60.0 + cat_rank) + (1.0 - a) / (60.0 + retrieval_rank)
        order = np.lexsort((ids, retrieval_rank, cat_rank, -fused))
        result[a] = ids[order[:limit]].tolist()
    return result, ids[:100].tolist()


def restore(mapping, stable, positions):
    ordered = [[] for _ in positions]
    for rid, pos in zip(stable['request_id'], positions):
        ordered[pos] = mapping.get(rid, [])
    return ordered


CONFIG = dict(name='fresh_personal', half_life=6, length=10, fresh=True, weights=(1.0, 2.0, 0.7, 0.5, 0.25), channels=(1.0, 1.0, 1.0))
ALPHA = 1.0


def recent_popularity(model):
    t = pl.col('event_time_offset_us')
    frame = (model.history.filter((t >= model.cutoff - DAY) & (t < model.cutoff) & (pl.col('event_type') == 'view'))
             .group_by('item_id').agg(pl.len().alias('views_24h'))
             .sort(['views_24h', 'item_id'], descending=[True, False]).collect())
    groups = defaultdict(list)
    index = model.generator.index
    for item in frame['item_id']:
        item = int(item)
        group = index.item_groups.get(item)
        if group is not None:
            groups[group].append(item)
    print('Групп со свежей популярностью:', len(groups), flush=True)
    return groups


def recent_items(model, row):
    timestamp = model.context_cutoff if model.context_cutoff is not None else row['anchor_view_offset_us']
    items, times, events, _, _ = model.user_prefix(row['user_id'], timestamp)
    seen, recent, ages = set(), [], []
    for j in range(len(items) - 1, -1, -1):
        item = int(items[j])
        if events[j] != 0 or item in seen:
            continue
        seen.add(item)
        recent.append(item)
        ages.append(max(0., (timestamp - int(times[j])) / (3600 * 10**6)))
        if len(recent) == 10:
            break
    return recent, np.asarray(ages, dtype=np.float64)


@torch.no_grad()
def attention_sources(model, row, channels):
    ids, features = model.attention_model.get_candidates(row, model.graph)
    if not len(ids):
        return {key: [] for key in channels}
    weights = model.attention_model.attention(torch.from_numpy(features.mean(axis=0))).numpy()
    result = {}
    for key in channels:
        adjusted = weights * np.asarray(key, dtype=np.float32)
        scores = features @ adjusted
        order = np.lexsort((ids, -scores))
        result[key] = model.generator.index.filter(ids[order].tolist(), row, model.n_candidates, False)
    return result


def fuse_sources(sources, weights, constant=60):
    scores = {}
    for items, weight in zip(sources, weights):
        if weight <= 0:
            continue
        for rank, item in enumerate(items, 1):
            scores[item] = scores.get(item, 0.) + weight / (constant + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


def eligible_candidates(index, row, candidates):
    group = index.get_group(row)
    contacted = index.contacts.get(row['user_id'], {})
    seen = set()
    result = []
    for rank, item in enumerate(candidates, 1):
        item = int(item)
        if group is None or item == row['anchor_item_id'] or item in contacted or item in seen or index.item_groups.get(item) != group:
            continue
        seen.add(item)
        result.append((rank, item))
    return result


def candidate_variants(model, batch, configs, fresh_groups):
    anchors = super(MultiSourceCatBoost, model).generate_candidates(batch)
    index = model.generator.index
    profiles = sorted({(c['half_life'], c['length']) for c in configs})
    channels = sorted({c['channels'] for c in configs})
    lengths = sorted({c['length'] for c in configs})
    use_fresh = any(c['fresh'] for c in configs)
    variants = {c['name']: [] for c in configs}
    for row, anchor in zip(batch.iter_rows(named=True), anchors):
        recent, ages = recent_items(model, row)
        weighted = {}
        for half, length in profiles:
            decay = np.exp2(-ages[:length] / half).astype(np.float32)
            weighted[half, length] = model.weighted_candidates(row, recent[:length], decay)
        attention = attention_sources(model, row, channels)
        repeat = {length: index.filter(recent[:length], row, model.n_candidates, False) for length in lengths}
        popularity = index.filter([], row, model.n_candidates, True)
        fresh = index.filter(fresh_groups.get(index.get_group(row), []), row, model.n_candidates, True) if use_fresh else popularity
        for c in configs:
            sources = [anchor, weighted[c['half_life'], c['length']], attention[c['channels']], repeat[c['length']], fresh if c['fresh'] else popularity]
            ranked = fuse_sources(sources, c['weights'], model.rrf_constant)
            ranked = index.filter(ranked, row, model.n_candidates, True)
            variants[c['name']].append(eligible_candidates(index, row, ranked))
    return variants


def rank_batch(model, batch, configs, fresh_groups, alphas):
    variants = candidate_variants(model, batch, configs, fresh_groups)
    rids = batch['request_id'].to_list()
    union = [list(dict.fromkeys(item for c in configs for _, item in variants[c['name']][j])) for j in range(len(rids))]
    data = model.make_combined_dataset(batch, union)
    matrix = data.select(model.features).to_numpy().astype(np.float32, copy=False)
    lookup = {(int(rid), int(item)): i for i, (rid, item) in enumerate(data.select('request_id', 'item_id').iter_rows())}
    rank_col = model.features.index('candidate_rank')
    output = {}
    for c in configs:
        name = c['name']
        entries = variants[name]
        positions, ranks, ids, sizes = [], [], [], []
        for rid, pairs in zip(rids, entries):
            start = len(positions)
            for rank, item in pairs:
                pos = lookup.get((int(rid), item))
                if pos is not None:
                    positions.append(pos)
                    ranks.append(rank)
                    ids.append(item)
            sizes.append(len(positions) - start)
        ranks = np.asarray(ranks, dtype=np.int64)
        ids = np.asarray(ids, dtype=np.int64)
        if positions:
            x = matrix[np.asarray(positions, dtype=np.int64)].copy()
            x[:, rank_col] = ranks
            scores = model.model.predict(x)
            del x
        else:
            scores = np.empty(0, dtype=np.float64)
        preds = {a: [] for a in alphas}
        retrieval = []
        offset = 0
        for size in sizes:
            end = offset + size
            ranked, retrieved = fused_lists(ids[offset:end], scores[offset:end], ranks[offset:end], alphas)
            for a in alphas:
                preds[a].append(ranked[a])
            retrieval.append(retrieved)
            offset = end
        output[name] = (preds, retrieval)
    return output


class Solution(MultiSourceCatBoost):
    context_cutoff = None
    attention_device = 'cpu'

    def load_attention(self, train_cutoff):
        if self.attention_model is not None:
            return
        self.attention_model = PackedAttention(k=100, window=10, max_hours=24, tau_hours=6, hidden_dim=32, epochs=self.attention_epochs, device=self.attention_device)
        if self.attention_path is None:
            print('Обучение attention с нуля', flush=True)
            self.attention_model.fit(self.history, self.catalog, train_cutoff)
        else:
            self.attention_model.attention.load_state_dict(torch.load(self.attention_path, map_location='cpu', weights_only=True))
            print('Загружены веса attention:', self.attention_path, flush=True)
        self.attention_model.history = self.history
        self.attention_model.catalog = self.catalog
        self.attention_model.attention.cpu().eval()
        self.attention_model.device = torch.device('cpu')
        self.attention_model.popular_items = {}
        self.attention_model.contacts = {}
        self.attention_model.item_groups = {}
        gc.collect()

    def build_timeline(self, requests):
        if self.context_cutoff is not None:
            requests = requests.with_columns(pl.lit(self.context_cutoff, dtype=pl.Int64).alias('anchor_view_offset_us'))
        return super().build_timeline(requests)

    def user_prefix(self, user, timestamp):
        return super().user_prefix(user, self.context_cutoff if self.context_cutoff is not None else timestamp)

    def recent_with_decay(self, row):
        if self.context_cutoff is not None:
            row = dict(row, anchor_view_offset_us=self.context_cutoff)
        return super().recent_with_decay(row)

    def personalized_scores(self, row, candidates):
        if self.context_cutoff is not None:
            row = dict(row, anchor_view_offset_us=self.context_cutoff)
        return super().personalized_scores(row, candidates)

    def fit(self, history, catalog, cutoff):
        self.history = history
        self.catalog = catalog
        self.cutoff = cutoff
        self.attention_model = None
        self.context_cutoff = None
        self.fitted = False
        past = history.filter(pl.col('event_time_offset_us') < cutoff)
        self.train_cutoff = past.select(pl.col('event_time_offset_us').quantile(0.8)).collect().item()
        requests, _ = stable_requests(make_legacy_validation(past.filter(pl.col('event_time_offset_us') >= self.train_cutoff), catalog))
        if requests.height > self.max_train_requests:
            requests = requests.sample(n=self.max_train_requests, seed=42).sort('request_id')
        requests = self.prepare_combined(requests, self.train_cutoff, generate=True)
        features, labels, groups = [], [], []
        for batch in tqdm(requests.iter_slices(self.batch_size), total=(requests.height + self.batch_size - 1) // self.batch_size, desc='Расчет обучающих признаков'):
            candidates = self.generate_candidates(batch)
            data = self.make_combined_dataset(batch, candidates)
            data = data.filter(pl.col('target').n_unique().over('request_id') > 1).sort('request_id')
            if data.height:
                features.append(data.select(self.features).to_numpy().astype(np.float32, copy=False))
                labels.append(data['target'].to_numpy())
                groups.append(data['request_id'].to_numpy().astype(np.int64))
        self.release_features()
        if not features:
            print('Нет обучающих групп с положительными и отрицательными примерами', flush=True)
            return self
        x = np.concatenate(features)
        y = np.concatenate(labels)
        group_ids = np.concatenate(groups)
        del features, labels, groups
        gc.collect()
        print('Обучающие строки:', len(y), '| Группы:', len(np.unique(group_ids)), flush=True)
        pool = Pool(x, label=y, group_id=group_ids, feature_names=self.features)
        del x, y, group_ids
        print('Обучение CatBoost', flush=True)
        self.model.fit(pool)
        del pool
        self.fitted = True
        gc.collect()
        return self

    def predict_at(self, requests, cutoff):
        requests = requests.collect() if isinstance(requests, pl.LazyFrame) else requests
        if requests.is_empty():
            return [], []
        history, original_cutoff = self.history, self.cutoff
        self.history = history.filter(pl.col('event_time_offset_us') < cutoff)
        self.cutoff = self.context_cutoff = cutoff
        if self.attention_model is not None:
            self.attention_model.history = self.history
        stable, positions = stable_requests(requests.drop('targets') if 'targets' in requests.columns else requests)
        prepared = self.prepare_combined(stable, cutoff, generate=True)
        fresh_groups = recent_popularity(self)
        predictions, retrieved = {}, {}
        batches = (prepared.height + INFERENCE_BATCH - 1) // INFERENCE_BATCH
        for i, batch in enumerate(tqdm(prepared.iter_slices(INFERENCE_BATCH), total=batches, desc='Предсказания')):
            output = rank_batch(self, batch, [CONFIG], fresh_groups, (ALPHA,))
            pred, retrieval = output[CONFIG['name']]
            predictions.update(zip(batch['request_id'], pred[ALPHA]))
            retrieved.update(zip(batch['request_id'], retrieval))
            if i % 10 == 0 or i + 1 == batches:
                print(f'Батчи: {i+1}/{batches}', flush=True)
        predictions = restore(predictions, stable, positions)
        retrieved = restore(retrieved, stable, positions)
        self.release_features()
        self.history, self.cutoff, self.context_cutoff = history, original_cutoff, None
        self.attention_model.history = history
        gc.collect()
        return predictions, retrieved

    def predict(self, requests):
        cutoff = int(self.history.select(pl.col('event_time_offset_us').max()).collect().item()) + 1
        print('Cutoff:', cutoff, '| Конфигурация:', CONFIG, flush=True)
        predictions, _ = self.predict_at(requests, cutoff)
        return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attention-weights', type=Path)
    parser.add_argument('--ranker-weights', type=Path)
    parser.add_argument('--attention-device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--validation-size', type=int, default=1000)
    args = parser.parse_args()
    if args.attention_weights is not None:
        args.attention_weights = args.attention_weights.resolve()
    if args.ranker_weights is not None:
        args.ranker_weights = args.ranker_weights.resolve()
    os.chdir(Path(__file__).resolve().parent)
    files = ('history.parquet', 'catalog.parquet', 'requests.parquet')
    if not all(Path('data', name).is_file() for name in files):
        download_data()
    history = pl.scan_parquet('data/history.parquet')
    catalog = pl.scan_parquet('data/catalog.parquet')
    requests = pl.scan_parquet('data/requests.parquet')
    train, _, cutoff = global_temporal_split(history)
    model = Solution(k=100, n_candidates=1000, iterations=200, depth=6, learning_rate=0.05, batch_size=64, task_type='CPU', max_train_requests=20000, attention_epochs=10, history_length=10, covisitation_history=5, attention_path=args.attention_weights)
    model.attention_device = args.attention_device if torch.cuda.is_available() else 'cpu'
    if args.ranker_weights is not None:
        if args.attention_weights is None or not args.attention_weights.is_file() or not args.ranker_weights.is_file():
            print('Для инференса с готовыми весами нужны оба файла: attention.pt и ranker.cbm', flush=True)
            return
        model.history, model.catalog, model.cutoff = history, catalog, cutoff
        model.train_cutoff = train.select(pl.col('event_time_offset_us').quantile(0.8)).collect().item()
        model.model.load_model(str(args.ranker_weights))
        if list(model.model.feature_names_) != model.features:
            print('Веса CatBoost не соответствуют признакам модели', flush=True)
            return
        model.fitted = True
    else:
        model.fit(history, catalog, cutoff)
    if not model.fitted:
        return
    if args.validate:
        end = int(history.select(pl.col('event_time_offset_us').max()).collect().item()) + 1
        split = max(int(np.ceil(cutoff)), end - DAY)
        if split < end:
            validation = make_validation(history, catalog, cutoff=split, sample_size=args.validation_size)
            if validation.height:
                predictions, retrieved = model.predict_at(validation, split)
                targets = validation['targets'].to_list()
                metrics = {'NDCG@10': float(np.mean([ndcg(p, t, 10) for p, t in zip(predictions, targets)])), 'Recall@100': float(np.mean([recall(p, t, 100) for p, t in zip(predictions, targets)])), 'RetrievalRecall@100': float(np.mean([recall(p, t, 100) for p, t in zip(retrieved, targets)])), 'queries': validation.height}
                print(metrics, flush=True)
                pl.DataFrame([metrics]).write_csv('validation_metrics.csv')
    print('Формирование answer.csv', flush=True)
    make_submission(model, requests, Path.cwd())


if __name__ == '__main__':
    main()

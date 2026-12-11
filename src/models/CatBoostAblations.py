import numpy as np
import polars as pl
from tqdm.auto import tqdm
from catboost import CatBoostRanker as Ranker, Pool
from src.models.HybridCatBoostRanker import HybridCatBoostRanker
from src.modules.make_validation import make_validation

class CatBoostAblations(HybridCatBoostRanker):
    def __init__(self, k=100, iterations=200, depth=6, learning_rate=0.05, attention_epochs=10, task_type="CPU", batch_size=128):
        super().__init__(k=k, iterations=iterations, depth=depth, learning_rate=learning_rate, n_negatives=100, attention_epochs=attention_epochs, device="cpu")
        self.params = dict(iterations=iterations, depth=depth, learning_rate=learning_rate, loss_function="YetiRank", eval_metric="NDCG:top=10", random_seed=42, verbose=100, thread_count=-1, task_type=task_type, allow_writing_files=False)
        self.batch_size = batch_size
        self.models = {}
        self.feature_sets = {}
        self.base_features = [f for f in self.features if f not in ["cosine_score", "attention_score"]]

    def sample_candidates(self, candidates, targets, cosine_scores, attention_scores):
        if self.sampling == "mixed":
            return super().sample_candidates(candidates, targets, cosine_scores, attention_scores)
        positives = [i for i in candidates if i in targets]
        negatives = [i for i in candidates if i not in targets]
        sampled = self.rng.choice(negatives, size=min(self.n_negatives, len(negatives)), replace=False).tolist() if negatives else []
        return positives + sampled

    def make_train_data(self, requests, sampling):
        self.sampling = sampling
        self.n_negatives = 100
        self.rng = np.random.default_rng(42)
        parts = []
        for batch in tqdm(requests.iter_slices(512), total=(requests.height + 511) // 512, desc=f"Training features: {sampling}"):
            data = self.make_dataset(batch, training=True)
            parts.append(data.select(["request_id", "target"] + self.features))
        return pl.concat(parts).sort("request_id")

    def fit_one(self, name, data, features):
        print(f"\nTraining {name}", flush=True)
        data = data.filter(pl.col("target").n_unique().over("request_id") > 1).sort("request_id")
        pool = Pool(data=data.select(features).to_numpy().astype(np.float32), label=data["target"].to_numpy(), group_id=data["request_id"].to_list(), feature_names=features)
        model = Ranker(**self.params)
        model.fit(pool)
        self.models[name] = model
        self.feature_sets[name] = features

    def fit(self, history, catalog, cutoff):
        self.history = history
        self.catalog = catalog
        self.cutoff = cutoff
        self.attention_model = None
        self.models.clear()
        self.feature_sets.clear()
        past = history.filter(pl.col("event_time_offset_us") < cutoff)
        train_cutoff = past.select(pl.col("event_time_offset_us").quantile(0.8)).collect().item()
        rank_history = past.filter(pl.col("event_time_offset_us") >= train_cutoff)
        requests = make_validation(rank_history, catalog).sort(["user_id", "microcat_id", "region_id"])
        if requests.height > 20000:
            requests = requests.sample(n=20000, seed=42)
        print("Preparing shared features...", flush=True)
        self.prepare_features(requests, train_cutoff)
        random100 = self.make_train_data(requests, "random")
        positives = random100.filter(pl.col("target") == 1)
        negatives = random100.filter(pl.col("target") == 0)
        negatives = negatives.with_columns(pl.Series("random_order", np.random.default_rng(42).random(negatives.height)))
        negatives = negatives.filter(pl.col("random_order").rank("ordinal").over("request_id") <= 50).drop("random_order")
        random50 = pl.concat([positives, negatives]).sort("request_id")
        del positives, negatives
        self.fit_one("CB", random50, self.base_features)
        self.fit_one("CB + Cosine", random50, self.base_features + ["cosine_score"])
        self.fit_one("CB + Attention", random50, self.base_features + ["attention_score"])
        self.fit_one("CB + Both", random50, self.features)
        del random50
        self.fit_one("CB + Both 100", random100, self.features)
        del random100
        mixed100 = self.make_train_data(requests, "mixed")
        self.fit_one("CB + Both Hard", mixed100, self.features)
        del mixed100
        return self

    def predict(self, requests):
        requests = requests.collect() if isinstance(requests, pl.LazyFrame) else requests
        print("Preparing shared validation features...", flush=True)
        self.prepare_features(requests, self.cutoff)
        predictions = {name: [] for name in self.models}
        with tqdm(total=requests.height, desc="Predicting", unit="requests") as progress:
            for batch in requests.iter_slices(self.batch_size):
                data = self.make_dataset(batch)
                request_ids = batch["request_id"].to_list()
                if data.is_empty():
                    for name in self.models:
                        predictions[name].extend([[] for _ in request_ids])
                    progress.update(batch.height)
                    continue
                for name, model in self.models.items():
                    features = self.feature_sets[name]
                    scores = model.predict(data.select(features).to_numpy().astype(np.float32))
                    ranked = data.select("request_id", "item_id").with_columns(pl.Series("score", scores))
                    ranked = ranked.sort(["request_id", "score", "item_id"], descending=[False, True, False])
                    ranked = ranked.group_by("request_id").agg(pl.col("item_id").head(self.k))
                    mapping = dict(ranked.iter_rows())
                    predictions[name].extend(mapping.get(r, []) for r in request_ids)
                progress.update(batch.height)
        return predictions

    def feature_importance(self, name):
        return pl.DataFrame({"feature": self.feature_sets[name], "importance": self.models[name].get_feature_importance(type="PredictionValuesChange")}).sort("importance", descending=True)
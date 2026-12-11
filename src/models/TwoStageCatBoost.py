import numpy as np
import polars as pl
from tqdm.auto import tqdm
from catboost import Pool
from src.models.CosineSimilarity import CosineBaseline
from src.models.CatBoostRanker import CatBoostRanker
from src.modules.make_validation import make_validation

class TwoStageCatBoost(CatBoostRanker):
    def __init__(self, k=100, n_candidates=300, iterations=300, depth=6, learning_rate=0.05, batch_size=256, task_type="CPU", max_train_requests=20000, use_rank=True):
        super().__init__(k=k, iterations=iterations, depth=depth, learning_rate=learning_rate)
        self.n_candidates = n_candidates
        self.batch_size = batch_size
        self.max_train_requests = max_train_requests
        self.generator = None
        if use_rank:
            self.features += ["candidate_rank"]
        self.model.set_params(task_type=task_type, thread_count=-1, allow_writing_files=False)

    def prepare_generator(self, cutoff):
        if self.generator is not None:
            self.generator.get_similar.cache_clear()
        self.generator = CosineBaseline(k=self.n_candidates)
        print("Fitting cosine candidate generator...", flush=True)
        self.generator.fit(self.history, self.catalog, cutoff)

    def prepare_requests(self, requests):
        item_dtype = self.items.schema["item_id"]
        requests = requests.with_columns(pl.col("anchor_item_id").cast(item_dtype), pl.col("anchor_view_offset_us").cast(pl.Int64))
        columns = ["microcat_id", "region_id", "location_id"]
        metadata = self.items.select(pl.col("item_id").alias("anchor_item_id"), *[pl.col(c).alias(f"catalog_{c}") for c in columns])
        requests = requests.join(metadata, on="anchor_item_id", how="left")
        requests = requests.with_columns([pl.coalesce(c, f"catalog_{c}").alias(c) if c in requests.columns else pl.col(f"catalog_{c}").alias(c) for c in columns]).drop([f"catalog_{c}" for c in columns])
        missing = requests.filter(pl.any_horizontal([pl.col(c).is_null() for c in columns]))
        if missing.height:
            keys = ["user_id", "anchor_item_id"]
            events = self.history.filter(pl.col("event_type") == "view").select("user_id", pl.col("item_id").cast(item_dtype).alias("anchor_item_id"), pl.col("event_time_offset_us").cast(pl.Int64).alias("anchor_view_offset_us"), *[pl.col(c).alias(f"history_{c}") for c in columns])
            events = events.join(missing.select(keys).unique().lazy(), on=keys, how="semi").sort("anchor_view_offset_us").collect()
            recovered = missing.select("request_id", *keys, "anchor_view_offset_us").sort("anchor_view_offset_us").join_asof(events, on="anchor_view_offset_us", by=keys, strategy="backward")
            requests = requests.join(recovered.select("request_id", *[f"history_{c}" for c in columns]), on="request_id", how="left")
            requests = requests.with_columns([pl.coalesce(c, f"history_{c}").alias(c) for c in columns]).drop([f"history_{c}" for c in columns])
        return requests

    def generate_candidates(self, requests):
        valid = requests.filter(pl.col("microcat_id").is_not_null() & pl.col("region_id").is_not_null())
        if valid.is_empty():
            return [[] for _ in range(requests.height)]
        predictions = self.generator.predict(valid.lazy())
        mapping = dict(zip(valid["request_id"], predictions))
        return [mapping.get(r, []) for r in requests["request_id"]]

    def make_dataset(self, requests, predictions, training=False):
        data = requests.select("request_id", "user_id", pl.col("anchor_view_offset_us").alias("timestamp"), pl.col("location_id").alias("anchor_location"))
        data = data.with_columns(pl.Series("item_id", predictions, dtype=pl.List(self.items.schema["item_id"])))
        data = data.with_columns(pl.int_ranges(1, pl.col("item_id").list.len() + 1, dtype=pl.Int32).alias("candidate_rank"))
        data = data.explode(["item_id", "candidate_rank"]).drop_nulls("item_id")
        data = data.join(self.items, on="item_id", how="inner").join(self.user_stats, on=["user_id", "item_id"], how="left")
        data = data.filter(pl.col("first_contact").is_null() | (pl.col("first_contact") >= pl.col("timestamp")))
        data = data.with_columns((pl.col("anchor_location") == pl.col("location_id")).fill_null(False).cast(pl.Int8).alias("same_location"), pl.col("user_views", "user_favorites").fill_null(0))
        if training:
            targets = requests.select("request_id", pl.col("targets").alias("item_id")).explode("item_id").drop_nulls("item_id").with_columns(pl.col("item_id").cast(self.items.schema["item_id"]), pl.lit(1).alias("target")).unique(["request_id", "item_id"])
            data = data.join(targets, on=["request_id", "item_id"], how="left").with_columns(pl.col("target").fill_null(0))
        return data.sort("request_id")

    def fit(self, history, catalog, cutoff):
        self.history = history
        self.catalog = catalog
        self.cutoff = cutoff
        past = history.filter(pl.col("event_time_offset_us") < cutoff)
        train_cutoff = past.select(pl.col("event_time_offset_us").quantile(0.8)).collect().item()
        rank_history = past.filter(pl.col("event_time_offset_us") >= train_cutoff)
        requests = make_validation(rank_history, catalog).sort(["user_id", "microcat_id", "region_id"])
        if requests.height > self.max_train_requests:
            requests = requests.sample(n=self.max_train_requests, seed=42)
        self.prepare_features(requests, train_cutoff)
        requests = self.prepare_requests(requests)
        self.prepare_generator(train_cutoff)
        parts = []
        for batch in tqdm(requests.iter_slices(self.batch_size), total=(requests.height + self.batch_size - 1) // self.batch_size, desc="Training candidates"):
            predictions = self.generate_candidates(batch)
            data = self.make_dataset(batch, predictions, training=True)
            data = data.filter(pl.col("target").n_unique().over("request_id") > 1)
            parts.append(data.select(["request_id", "target"] + self.features))
        train = pl.concat(parts).sort("request_id")
        del parts
        self.generator.get_similar.cache_clear()
        self.generator = None
        if train.is_empty():
            raise ValueError("No training groups with positive and negative candidates")
        print("Training rows:", train.height)
        print("Training groups:", train["request_id"].n_unique())
        pool = Pool(data=train.select(self.features).to_numpy().astype(np.float32), label=train["target"].to_numpy(), group_id=train["request_id"].to_list(), feature_names=self.features)
        self.model.fit(pool)
        return self

    def predict(self, requests):
        requests = requests.collect() if isinstance(requests, pl.LazyFrame) else requests
        request_order = requests["request_id"].to_list()
        self.prepare_features(requests, self.cutoff)
        requests = self.prepare_requests(requests)
        self.prepare_generator(self.cutoff)
        mapping = {}
        candidate_recalls = []
        candidate_recalls100 = []
        for batch in tqdm(requests.iter_slices(self.batch_size), total=(requests.height + self.batch_size - 1) // self.batch_size, desc="Predicting"):
            candidates = self.generate_candidates(batch)
            if "targets" in batch.columns:
                for p, t in zip(candidates, batch["targets"].to_list()):
                    if t:
                        candidate_recalls.append(len(set(p) & set(t)) / len(set(t)))
                        candidate_recalls100.append(len(set(p[:100]) & set(t)) / len(set(t)))
            data = self.make_dataset(batch, candidates)
            if data.is_empty():
                continue
            scores = self.model.predict(data.select(self.features).to_numpy().astype(np.float32))
            ranked = data.select("request_id", "item_id", "candidate_rank").with_columns(pl.Series("score", scores)).sort(["request_id", "score", "candidate_rank"], descending=[False, True, False])
            ranked = ranked.group_by("request_id").agg(pl.col("item_id").head(self.k))
            mapping.update(dict(ranked.iter_rows()))
        if candidate_recalls:
            print("Candidate Recall@100:", np.mean(candidate_recalls100))
            print(f"Candidate Recall@{self.n_candidates}:", np.mean(candidate_recalls))
        return [mapping.get(r, []) for r in request_order]
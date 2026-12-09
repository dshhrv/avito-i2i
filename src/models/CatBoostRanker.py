import numpy as np
import polars as pl
from catboost import CatBoostRanker as Ranker, Pool
from src.modules.make_validation import make_validation

class CatBoostRanker:
    def __init__(self, k=10, iterations=500, depth=6, learning_rate=0.05, n_negatives=50):
        self.k = k
        self.n_negatives = n_negatives
        self.rng = np.random.default_rng(42)
        self.features = ["views", "favorites", "messages", "conversion", "same_location", "user_views", "user_favorites"]
        self.model = Ranker(iterations=iterations, depth=depth, learning_rate=learning_rate, loss_function="YetiRank", eval_metric="NDCG:top=10", random_seed=42, verbose=100, thread_count=4)

    def prepare_features(self, requests, cutoff):
        past = self.history.filter(pl.col("event_time_offset_us") < cutoff)
        stats = past.group_by("item_id").agg(
            (pl.col("event_type") == "view").sum().alias("views"),
            (pl.col("event_type") == "favorite").sum().alias("favorites"),
            (pl.col("event_type") == "first_text_message").sum().alias("messages")
        )
        self.items = self.catalog.join(stats, on="item_id", how="left").with_columns(pl.col("views", "favorites", "messages").fill_null(0)).with_columns((pl.col("messages") / (pl.col("views") + 1)).alias("conversion")).collect()
        self.groups = {(m, r): items for m, r, items in self.items.group_by("microcat_id", "region_id").agg("item_id").iter_rows()}
        self.metadata = {i: (m, r, l) for i, m, r, l in self.items.select("item_id", "microcat_id", "region_id", "location_id").iter_rows()}
        users = requests.select("user_id").unique().lazy()
        t = pl.col("event_time_offset_us")
        e = pl.col("event_type")
        self.user_stats = (
            self.history.join(users, on="user_id", how="semi")
            .join(self.catalog.select("item_id"), on="item_id", how="semi")
            .filter((t < cutoff) | (e == "first_text_message"))
            .group_by("user_id", "item_id")
            .agg(((e == "view") & (t < cutoff)).sum().alias("user_views"), ((e == "favorite") & (t < cutoff)).sum().alias("user_favorites"), t.filter(e == "first_text_message").min().alias("first_contact"))
            .collect()
        )

    def make_dataset(self, requests, training=False):
        rows = []
        for row in requests.iter_rows(named=True):
            anchor = row["anchor_item_id"]
            microcat, region, location = self.metadata.get(anchor, (None, None, None))
            group = (row.get("microcat_id", microcat), row.get("region_id", region))
            location = row.get("location_id", location)
            candidates = [i for i in self.groups.get(group, []) if i != anchor]
            targets = set(row.get("targets", []))
            if training:
                positives = [i for i in candidates if i in targets]
                negatives = [i for i in candidates if i not in targets]
                negatives = self.rng.choice(negatives, size=min(self.n_negatives, len(negatives)), replace=False).tolist() if negatives else []
                candidates = positives + negatives
            rows.extend((row["request_id"], row["user_id"], i, row["anchor_view_offset_us"], location, int(i in targets)) for i in candidates)
        data = pl.DataFrame(rows, schema={"request_id": requests.schema["request_id"], "user_id": self.user_stats.schema["user_id"], "item_id": self.items.schema["item_id"], "timestamp": pl.Int64, "anchor_location": self.items.schema["location_id"], "target": pl.Int8}, orient="row")
        data = data.join(self.items, on="item_id").join(self.user_stats, on=["user_id", "item_id"], how="left")
        data = data.filter(pl.col("first_contact").is_null() | (pl.col("first_contact") >= pl.col("timestamp")))
        data = data.with_columns((pl.col("anchor_location") == pl.col("location_id")).fill_null(False).cast(pl.Int8).alias("same_location"), pl.col("user_views", "user_favorites").fill_null(0))
        return data.sort("request_id")

    def fit(self, history, catalog, cutoff):
        self.history = history
        self.catalog = catalog
        self.cutoff = cutoff
        past = history.filter(pl.col("event_time_offset_us") < cutoff)
        train_cutoff = past.select(pl.col("event_time_offset_us").quantile(0.8)).collect().item()
        rank_history = past.filter(pl.col("event_time_offset_us") >= train_cutoff)
        requests = make_validation(rank_history, catalog)
        if requests.height > 20000:
            requests = requests.sample(n=20000, seed=42)
        self.prepare_features(requests, train_cutoff)
        train = self.make_dataset(requests, training=True)
        train = train.filter(pl.col("target").n_unique().over("request_id") > 1)
        pool = Pool(data=train.select(self.features).to_numpy(), label=train["target"].to_numpy(), group_id=train["request_id"].to_list(), feature_names=self.features)
        self.model.fit(pool)
        return self

    def predict(self, requests):
        requests = requests.collect() if isinstance(requests, pl.LazyFrame) else requests
        self.prepare_features(requests, self.cutoff)
        predictions = []
        for batch in requests.iter_slices(32):
            data = self.make_dataset(batch)
            if data.is_empty():
                predictions.extend([[] for _ in range(batch.height)])
                continue
            scores = self.model.predict(data.select(self.features).to_numpy())
            ranked = data.with_columns(pl.Series("score", scores)).sort(["request_id", "score"], descending=[False, True])
            ranked = ranked.group_by("request_id").agg(pl.col("item_id").head(self.k))
            mapping = dict(ranked.iter_rows())
            predictions.extend(mapping.get(r, []) for r in batch["request_id"])
        return predictions
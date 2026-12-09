import numpy as np
import polars as pl
from collections import defaultdict

class PopularityBaseline:
    def __init__(self, k=10):
        self.k = k

    def fit(self, history, catalog, cutoff):
        popularity = history.filter((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") < cutoff)).group_by("item_id").agg(pl.len().alias("popularity"))
        items = catalog.join(popularity, on="item_id", how="left").with_columns(pl.col("popularity").fill_null(0)).sort(["popularity", "item_id"], descending=[True, False]).collect()
        self.item_groups = {}
        self.popular_items = defaultdict(list)
        for item, microcat, region in items.select("item_id", "microcat_id", "region_id").iter_rows():
            self.item_groups[item] = (microcat, region)
            self.popular_items[(microcat, region)].append(item)
        self.contacts = defaultdict(dict)
        contacts = history.filter(pl.col("event_type") == "first_text_message").group_by("user_id", "item_id").agg(pl.col("event_time_offset_us").min()).collect()
        for user, item, timestamp in contacts.iter_rows():
            self.contacts[user][item] = timestamp
        return self

    def predict(self, requests):
        predictions = []
        for row in requests.collect().iter_rows(named=True):
            user = row["user_id"]
            anchor = row["anchor_item_id"]
            timestamp = row["anchor_view_offset_us"]
            if "microcat_id" in row and "region_id" in row:
                group = (row["microcat_id"], row["region_id"])
            else:
                group = self.item_groups[anchor]
            contacted = self.contacts.get(user, {})
            candidates = []
            for item in self.popular_items[group]:
                if item != anchor and contacted.get(item, np.inf) >= timestamp:
                    candidates.append(item)
                if len(candidates) == self.k:
                    break
            predictions.append(candidates)
        return predictions
import polars as pl
from collections import defaultdict
from itertools import chain

class CandidateIndex:
    def fit(self, history, catalog, cutoff):
        popularity = history.filter((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") < cutoff)).group_by("item_id").agg(pl.len().alias("popularity"))
        items = catalog.join(popularity, on="item_id", how="left").with_columns(pl.col("popularity").fill_null(0)).sort(["popularity", "item_id"], descending=[True, False]).collect()
        self.item_groups = {}
        self.groups = defaultdict(list)
        for item, microcat, region in items.select("item_id", "microcat_id", "region_id").iter_rows():
            self.item_groups[item] = (microcat, region)
            self.groups[(microcat, region)].append(item)
        self.contacts = defaultdict(dict)
        contacts = history.filter(pl.col("event_type") == "first_text_message").group_by("user_id", "item_id").agg(pl.col("event_time_offset_us").min()).collect()
        for user, item, timestamp in contacts.iter_rows():
            self.contacts[user][item] = timestamp
        return self

    def get_group(self, row):
        if row.get("microcat_id") is not None and row.get("region_id") is not None:
            return row["microcat_id"], row["region_id"]
        return self.item_groups.get(row["anchor_item_id"])

    def filter(self, ranked, row, k, fallback=True):
        group = self.get_group(row)
        anchor = row["anchor_item_id"]
        timestamp = row["anchor_view_offset_us"]
        contacted = self.contacts.get(row["user_id"], {})
        candidates = []
        seen = {anchor}
        if fallback:
            ranked = chain(ranked, self.groups.get(group, []))
        for item in ranked:
            if item in seen or self.item_groups.get(item) != group:
                continue
            if contacted.get(item, float("inf")) < timestamp:
                continue
            candidates.append(item)
            seen.add(item)
            if len(candidates) == k:
                break
        return candidates
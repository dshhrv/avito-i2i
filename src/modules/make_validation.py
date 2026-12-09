import polars as pl

def make_validation(val, catalog):
    val_requests = (
        val.filter(pl.col("event_type") == "view")
        .sort("event_time_offset_us")
        .group_by("user_id", "microcat_id", "region_id")
        .agg(pl.col("item_id").first().alias("anchor_item_id"), pl.col("event_time_offset_us").first().alias("anchor_view_offset_us"))
        .with_row_index("request_id")
        .collect()
        .lazy()
    )
    val_targets = (
        val.filter(pl.col("event_type") == "first_text_message")
        .join(val_requests, on=["user_id", "microcat_id", "region_id"])
        .filter((pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us")) & (pl.col("item_id") != pl.col("anchor_item_id")))
        .join(catalog.select("item_id"), on="item_id", how="semi")
        .group_by("request_id")
        .agg(pl.col("item_id").unique().alias("targets"))
    )
    return val_requests.join(val_targets, on="request_id").collect()
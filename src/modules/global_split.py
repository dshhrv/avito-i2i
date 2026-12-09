import polars as pl

def global_temporal_split(history, train_ratio=0.8):
    cutoff = history.select(pl.col("event_time_offset_us").quantile(train_ratio)).collect().item()
    train = history.filter(pl.col("event_time_offset_us") < cutoff)
    val = history.filter(pl.col("event_time_offset_us") >= cutoff)
    return train, val, cutoff
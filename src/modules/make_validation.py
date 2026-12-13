import polars as pl

DAY = 24 * 3600 * 10**6


def make_legacy_validation(val, catalog):
    val = val.lazy() if isinstance(val, pl.DataFrame) else val
    catalog = catalog.lazy() if isinstance(catalog, pl.DataFrame) else catalog
    val_requests = (val.filter(pl.col('event_type') == 'view')
                    .sort('event_time_offset_us')
                    .group_by('user_id', 'microcat_id', 'region_id')
                    .agg(pl.col('item_id').first().alias('anchor_item_id'), pl.col('event_time_offset_us').first().alias('anchor_view_offset_us'))
                    .with_row_index('request_id').collect().lazy())
    val_targets = (val.filter(pl.col('event_type') == 'first_text_message')
                   .join(val_requests, on=['user_id', 'microcat_id', 'region_id'])
                   .filter((pl.col('event_time_offset_us') > pl.col('anchor_view_offset_us')) & (pl.col('item_id') != pl.col('anchor_item_id')))
                   .join(catalog.select('item_id'), on='item_id', how='semi')
                   .group_by('request_id').agg(pl.col('item_id').unique().alias('targets')))
    return (val_requests.join(val_targets, on='request_id').collect().drop('request_id')
            .sort(['user_id', 'microcat_id', 'region_id']).with_columns(pl.col('targets').list.sort()).with_row_index('request_id'))


def make_validation(history, catalog, cutoff=None, sample_size=None, seed=42):
    if cutoff is None:
        return make_legacy_validation(history, catalog)
    history = history.lazy() if isinstance(history, pl.DataFrame) else history
    catalog = catalog.lazy() if isinstance(catalog, pl.DataFrame) else catalog
    before = history.filter(pl.col('event_time_offset_us') < cutoff)
    active = catalog.select('item_id', 'microcat_id', 'region_id').drop_nulls().unique()
    contacts = before.filter(pl.col('event_type') == 'first_text_message').select('user_id', 'item_id').unique()
    future = (history.filter((pl.col('event_time_offset_us') >= cutoff) & (pl.col('event_time_offset_us') < cutoff + DAY) & (pl.col('event_type') == 'first_text_message'))
              .select('user_id', 'item_id', 'microcat_id', 'region_id').drop_nulls()
              .join(active, on=['item_id', 'microcat_id', 'region_id'], how='semi')
              .join(contacts, on=['user_id', 'item_id'], how='anti').unique())
    keys = ['user_id', 'microcat_id', 'region_id']
    anchors = (before.filter((pl.col('event_type') == 'view') & (pl.col('event_time_offset_us') >= cutoff - DAY))
               .select(*keys, 'item_id', 'event_time_offset_us').drop_nulls()
               .join(future.select(keys).unique(), on=keys, how='semi')
               .sort(['event_time_offset_us', 'item_id'])
               .group_by(keys).agg(pl.col('item_id').first().alias('anchor_item_id'), pl.col('event_time_offset_us').first().alias('anchor_view_offset_us')))
    eligible = (future.join(anchors, on=keys, how='inner')
                .filter(pl.col('item_id') != pl.col('anchor_item_id'))
                .group_by(keys + ['anchor_item_id', 'anchor_view_offset_us']).agg(pl.col('item_id').unique().sort().alias('targets'))
                .sort(keys + ['anchor_item_id', 'anchor_view_offset_us']).collect())
    if sample_size is not None and eligible.height > sample_size:
        eligible = eligible.sample(n=sample_size, seed=seed).sort(keys + ['anchor_item_id', 'anchor_view_offset_us'])
    return eligible.with_row_index('request_id')

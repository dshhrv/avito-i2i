import csv
import os
from collections import defaultdict
from pathlib import Path

import polars as pl


def filter_items(items, user, anchor, group, item_groups, contacts):
    kept, seen = [], set()
    for item in map(int, items):
        if item == anchor or item in seen or (user, item) in contacts:
            continue
        if not group or item_groups.get(item) != group:
            continue
        kept.append(item)
        seen.add(item)
        if len(kept) == 10:
            break
    return kept


def make_filtered_submission(predictions, requests, history, catalog, output_dir='.'):
    output = Path(output_dir) / 'answer.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)

    history = history.lazy() if isinstance(history, pl.DataFrame) else history
    catalog = catalog.lazy() if isinstance(catalog, pl.DataFrame) else catalog
    requests = requests.collect() if isinstance(requests, pl.LazyFrame) else requests

    req = requests.select(
        pl.col('request_id').cast(pl.String),
        pl.col('user_id', 'anchor_item_id', 'anchor_view_offset_us').cast(pl.Int64)
    )

    if req.is_empty() or req['request_id'].n_unique() != req.height or sum(req.null_count().row(0)):
        return

    if len(predictions) != req.height:
        return

    rows = list(zip(req['request_id'].to_list(), predictions))
    request_map = {rid: (user, anchor, ts) for rid, user, anchor, ts in req.iter_rows()}

    relevant = set(req['anchor_item_id'].to_list())
    relevant.update(int(item) for _, items in rows for item in items)
    relevant = pl.DataFrame({'item_id': list(relevant)}, schema={'item_id': pl.Int64}).lazy()

    items = (
        catalog.select(pl.col('item_id', 'microcat_id', 'region_id').cast(pl.Int64))
        .join(relevant, on='item_id', how='semi')
        .drop_nulls()
        .unique()
        .collect()
    )

    item_groups = defaultdict(set)
    for item, microcat, region in items.iter_rows():
        item_groups[item].add((microcat, region))

    del items, relevant

    anchor_keys = req.select('user_id', pl.col('anchor_item_id').alias('item_id')).unique().lazy()

    events = (
        history.filter(pl.col('event_type') == 'view')
        .select(pl.col('user_id', 'item_id', 'event_time_offset_us', 'microcat_id', 'region_id').cast(pl.Int64))
        .join(anchor_keys, on=['user_id', 'item_id'], how='semi')
        .join(req.lazy().rename({'anchor_item_id': 'item_id'}), on=['user_id', 'item_id'], how='inner')
        .filter(pl.col('event_time_offset_us') <= pl.col('anchor_view_offset_us'))
        .drop_nulls(['microcat_id', 'region_id'])
        .filter(pl.col('event_time_offset_us') == pl.col('event_time_offset_us').max().over('request_id'))
        .select('request_id', 'microcat_id', 'region_id')
        .unique()
        .collect()
    )

    history_groups = defaultdict(set)
    for rid, microcat, region in events.iter_rows():
        history_groups[rid].add((microcat, region))

    del events

    groups = {}
    for rid, (_, anchor, _) in request_map.items():
        a = item_groups.get(anchor, set())
        b = history_groups.get(rid, set())
        group = a & b if a and b else a or b
        groups[rid] = group if len(group) == 1 else set()

    contacted = (
        history.filter(pl.col('event_type') == 'first_text_message')
        .select(pl.col('user_id', 'item_id').cast(pl.Int64))
        .join(req.select('user_id').unique().lazy(), on='user_id', how='semi')
        .unique()
        .collect()
    )

    contacts = set(contacted.iter_rows())
    del contacted

    fixed = []
    for rid, items in rows:
        user, anchor, _ = request_map[rid]
        fixed.append((rid, filter_items(items, user, anchor, groups[rid], item_groups, contacts)))

    tmp = output.with_suffix('.csv.tmp')

    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['request_id', 'item_ids'])
        writer.writerows((rid, ' '.join(map(str, items))) for rid, items in fixed)

    with tmp.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        header_ok = reader.fieldnames == ['request_id', 'item_ids']
        saved = [(r['request_id'], list(map(int, r['item_ids'].split()))) for r in reader]

    valid = header_ok and saved == fixed and [rid for rid, _ in saved] == req['request_id'].to_list()

    if valid:
        for rid, items in saved:
            user, anchor, _ = request_map[rid]
            if filter_items(items, user, anchor, groups[rid], item_groups, contacts) != items:
                valid = False
                break

    if not valid:
        tmp.unlink(missing_ok=True)
        return

    os.replace(tmp, output)
    return output


def make_submission(model, requests, output_dir='.'):
    if isinstance(requests, (str, Path)):
        requests = pl.read_parquet(requests)
    elif isinstance(requests, pl.LazyFrame):
        requests = requests.collect()

    predictions = model.predict(requests.lazy())
    return make_filtered_submission(predictions, requests, model.history, model.catalog, output_dir)
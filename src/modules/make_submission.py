import csv
from pathlib import Path
import polars as pl


def make_submission(model, requests, output_dir='.'):
    if isinstance(requests, (str, Path)):
        requests = pl.read_parquet(requests)
    elif isinstance(requests, pl.LazyFrame):
        requests = requests.collect()

    predictions = model.predict(requests.lazy())
    output = Path(output_dir) / 'answer.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [(rid, list(dict.fromkeys(items))[:10]) for rid, items in zip(requests['request_id'], predictions)]

    with output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['request_id', 'item_ids'])
        writer.writerows((rid, ' '.join(map(str, items))) for rid, items in rows)

    print('Saved:', output, '| Requests:', len(rows), '/', requests.height, '| Fewer than 10:', sum(len(items) < 10 for _, items in rows))
    return output

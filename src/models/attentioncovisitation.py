import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from itertools import chain
from src.models.PopularityBaseline import PopularityBaseline
from src.modules.make_validation import make_validation

class EventAttention(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.keys = nn.Parameter(torch.randn(3, hidden_dim) * 0.1)
        self.scale = hidden_dim ** 0.5

    def forward(self, context):
        return torch.softmax(self.query(context) @ self.keys.T / self.scale, dim=-1)


class AttentionCovisitation(PopularityBaseline):
    def __init__(self, k=10, window=10, max_hours=24, tau_hours=6, hidden_dim=32, epochs=10, lr=1e-3, top_neighbors=300, n_negatives=5, device="cpu"):
        super().__init__(k)
        self.window = window
        self.max_dt = max_hours * 3600 * 10**6
        self.tau = tau_hours * 3600 * 10**6
        self.epochs = epochs
        self.lr = lr
        self.top_neighbors = top_neighbors
        self.n_negatives = n_negatives
        self.device = torch.device(device)
        self.rng = np.random.default_rng(42)
        self.channels = ["view", "favorite", "first_text_message"]
        torch.manual_seed(42)
        self.attention = EventAttention(hidden_dim).to(self.device)

    def build_graph(self, cutoff, anchor_ids):
        events = (
            self.history.filter((pl.col("event_time_offset_us") < cutoff) & pl.col("event_type").is_in(self.channels))
            .select("user_id", "item_id", "microcat_id", "region_id", "event_type", pl.col("event_time_offset_us").cast(pl.Int64))
            .sort(["user_id", "microcat_id", "region_id", "event_time_offset_us"])
            .collect()
        )
        keys = ["anchor", "microcat_id", "region_id"]
        parts = []
        for step in range(1, self.window + 1):
            pairs = events.select(
                pl.col("item_id").alias("anchor"),
                pl.col("item_id").shift(-step).alias("item_id"),
                pl.col("microcat_id"),
                pl.col("region_id"),
                pl.col("event_type"),
                pl.col("event_type").shift(-step).alias("next_event"),
                (pl.col("event_time_offset_us").shift(-step) - pl.col("event_time_offset_us")).alias("dt"),
                pl.all_horizontal([pl.col(c) == pl.col(c).shift(-step) for c in ["user_id", "microcat_id", "region_id"]]).alias("valid")
            )
            pairs = pairs.filter(pl.col("valid") & pl.col("anchor").is_in(anchor_ids) & (pl.col("event_type") == "view") & (pl.col("anchor") != pl.col("item_id")) & (pl.col("dt") > 0) & (pl.col("dt") <= self.max_dt))
            pairs = pairs.with_columns((-pl.col("dt") / self.tau).exp().cast(pl.Float32).alias("decay"))
            parts.append(pairs.group_by(keys + ["item_id"]).agg([pl.when(pl.col("next_event") == e).then(pl.col("decay")).otherwise(0.0).sum().alias(e) for e in self.channels]))
            print(f"Co-visitation: {step}/{self.window}", flush=True)
        del events
        graph = pl.concat(parts).group_by(keys + ["item_id"]).agg(pl.col(self.channels).sum())
        del parts
        graph = graph.join(self.catalog.select("item_id", "microcat_id", "region_id").collect(), on=["item_id", "microcat_id", "region_id"], how="semi")
        graph = graph.filter(pl.any_horizontal([(pl.col(c) > 0) & (pl.col(c).rank("ordinal", descending=True).over(keys) <= self.top_neighbors) for c in self.channels]))
        return {key: (frame["item_id"].to_numpy(), np.log1p(frame.select(self.channels).to_numpy()).astype(np.float32)) for key, frame in graph.partition_by(keys, as_dict=True).items()}

    def get_group(self, row):
        if row.get("microcat_id") is not None and row.get("region_id") is not None:
            return row["microcat_id"], row["region_id"]
        return self.item_groups.get(row["anchor_item_id"])

    def get_candidates(self, row, graph):
        group = self.get_group(row)
        anchor = row["anchor_item_id"]
        if group is None or (anchor, *group) not in graph:
            return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float32)
        ids, features = graph[(anchor, *group)]
        contacted = self.contacts.get(row["user_id"], {})
        timestamp = row["anchor_view_offset_us"]
        mask = np.array([i != anchor and contacted.get(i, np.inf) >= timestamp for i in ids], dtype=bool)
        return ids[mask], features[mask]

    def fit(self, history, catalog, cutoff):
        super().fit(history, catalog, cutoff)
        self.history = history
        self.catalog = catalog
        self.cutoff = cutoff
        past = history.filter(pl.col("event_time_offset_us") < cutoff)
        train_cutoff = past.select(pl.col("event_time_offset_us").quantile(0.8)).collect().item()
        rank_history = past.filter(pl.col("event_time_offset_us") >= train_cutoff)
        requests = make_validation(rank_history, catalog)
        graph = self.build_graph(train_cutoff, requests["anchor_item_id"].unique().to_list())
        contexts, positives, negatives = [], [], []
        for row in requests.iter_rows(named=True):
            ids, features = self.get_candidates(row, graph)
            if len(ids) == 0:
                continue
            mask = np.isin(ids, row["targets"])
            pos = np.flatnonzero(mask)
            neg = np.flatnonzero(~mask)
            if len(pos) == 0 or len(neg) == 0:
                continue
            pos = np.repeat(pos, self.n_negatives)
            neg = self.rng.choice(neg, size=len(pos), replace=True)
            contexts.append(np.repeat(features.mean(axis=0)[None, :], len(pos), axis=0))
            positives.append(features[pos])
            negatives.append(features[neg])
        del graph
        if not positives:
            raise ValueError("No positive-negative training pairs")
        dataset = TensorDataset(*[torch.from_numpy(np.concatenate(x)) for x in [contexts, positives, negatives]])
        loader = DataLoader(dataset, batch_size=1024, shuffle=True)
        optimizer = torch.optim.AdamW(self.attention.parameters(), lr=self.lr)
        self.attention.train()
        for epoch in range(self.epochs):
            losses = []
            for context, pos, neg in loader:
                context, pos, neg = context.to(self.device), pos.to(self.device), neg.to(self.device)
                weights = self.attention(context)
                pos_scores = (weights * pos).sum(dim=-1)
                neg_scores = (weights * neg).sum(dim=-1)
                loss = F.softplus(neg_scores - pos_scores).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            print(f"Epoch {epoch + 1}/{self.epochs}: Loss = {np.mean(losses):.6f}", flush=True)
        self.attention.eval()
        with torch.no_grad():
            weights = self.attention(dataset.tensors[0][:4096].to(self.device)).mean(dim=0).cpu().numpy()
        print("Mean attention:", dict(zip(self.channels, weights)))
        return self

    @torch.no_grad()
    def predict(self, requests):
        requests = requests.collect() if isinstance(requests, pl.LazyFrame) else requests
        graph = self.build_graph(self.cutoff, requests["anchor_item_id"].unique().to_list())
        self.attention.cpu().eval()
        predictions = []
        for row in requests.iter_rows(named=True):
            ids, features = self.get_candidates(row, graph)
            group = self.get_group(row)
            ranked = []
            if len(ids):
                context = torch.from_numpy(features.mean(axis=0))
                weights = self.attention(context).numpy()
                scores = features @ weights
                ranked = ids[np.argsort(-scores)].tolist()
            contacted = self.contacts.get(row["user_id"], {})
            timestamp = row["anchor_view_offset_us"]
            seen = {row["anchor_item_id"]}
            candidates = []
            for item in chain(ranked, self.popular_items.get(group, [])):
                if item not in seen and contacted.get(item, np.inf) >= timestamp:
                    candidates.append(item)
                    seen.add(item)
                if len(candidates) == self.k:
                    break
            predictions.append(candidates)
        self.attention.to(self.device)
        return predictions
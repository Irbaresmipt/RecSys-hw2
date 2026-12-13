import ast
import csv
import gzip
import hashlib
import heapq
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _parse_ratings(s):
    if not s:
        return {}
    try:                      
        return json.loads(s.replace("'", '"'))
    except json.JSONDecodeError:
        return ast.literal_eval(s)


def iter_records(path):
    csv.field_size_limit(2**31 - 1)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _clean(d):
    return {str(k): int(float(v)) for k, v in (d or {}).items() if float(v) in (0.0, 1.0)}


def iter_users(path):
    for rec in iter_records(path):
        if "trainRatings" not in rec:
            raise ValueError(f"В записи нет trainRatings, ключи: {list(rec)[:10]}")
        yield (rec["userId"], _clean(_parse_ratings(rec["trainRatings"])),
               _clean(_parse_ratings(rec["testRatings"])))


def _hash(seed, key):
    return int.from_bytes(hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest(), "big")


def sample_users(path, cfg):
    heap, items = [], set()
    stats = dict(users=0, train_interactions=0, test_interactions=0, eligible_users=0)
    for uid, tr, te in iter_users(path):
        stats["users"] += 1
        stats["train_interactions"] += len(tr)
        stats["test_interactions"] += len(te)
        items.update(tr)
        items.update(te)
        if sum(tr.values()) < cfg.min_train_pos:
            continue
        stats["eligible_users"] += 1
        entry = (-_hash(cfg.seed, uid), uid, tr, te)
        if cfg.n_users == 0 or len(heap) < cfg.n_users:
            heapq.heappush(heap, entry)
        elif entry[0] > heap[0][0]:
            heapq.heapreplace(heap, entry)
    stats["items"] = len(items)
    users = [(u, tr, te) for _, u, tr, te in sorted(heap, key=lambda e: e[1])]
    return users, stats


def load_meta(path, wanted):
    meta = {}
    for rec in iter_records(path):
        iid = rec["itemId"]
        if iid not in wanted:
            continue
        title, body = (rec.get("title") or "").strip(), (rec.get("content") or "").strip()
        if title or body:
            meta[iid] = (title, body)
    return meta


@dataclass
class Dataset:
    user_ids: list
    item_ids: list
    titles: list
    texts: list
    pos: dict
    neg: dict
    seen_train: sp.csr_matrix
    test_targets_total: np.ndarray
    stats: pd.DataFrame

    @property
    def n_users(self):
        return len(self.user_ids)

    @property
    def n_items(self):
        return len(self.item_ids)


def build_dataset(cfg):
    users, before = sample_users(f"{cfg.data_dir}/user_ratings.gz", cfg)
    if not users:
        raise ValueError("После фильтра не осталось пользователей")

    splits = []
    hist_count = {}
    for uid, tr, _ in users:
        keys = sorted(tr)
        rng = np.random.default_rng(_hash(cfg.seed, "split:" + uid))
        order = rng.permutation(len(keys))
        cuts = np.cumsum([cfg.frac_history, cfg.frac_attr, cfg.frac_rank])
        cuts = np.round(cuts * len(keys)).astype(int)
        parts = [[keys[i] for i in p] for p in np.split(order, cuts)]
        splits.append(dict(zip(("history", "attr", "rank", "valid"), parts)))
        for k in parts[0]:
            hist_count[k] = hist_count.get(k, 0) + 1

    frequent = {k for k, c in hist_count.items() if c >= cfg.min_item_count}
    meta = load_meta(f"{cfg.data_dir}/item_meta.gz", frequent)
    item_ids = sorted(meta)
    index = {k: i for i, k in enumerate(item_ids)}
    shape = (len(users), len(item_ids))

    def matrix(rows_keys):
        r, c = [], []
        for u, keys in enumerate(rows_keys):
            for k in keys:
                if k in index:
                    r.append(u)
                    c.append(index[k])
        m = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=shape)
        m.sort_indices()
        return m

    pos, neg = {}, {}
    for name in ("history", "attr", "rank", "valid"):
        pos[name] = matrix([[k for k in s[name] if tr[k] == 1] for s, (_, tr, _) in zip(splits, users)])
        neg[name] = matrix([[k for k in s[name] if tr[k] == 0] for s, (_, tr, _) in zip(splits, users)])
    # на тесте объект из trainRatings считается уже виденным
    seen = matrix([list(tr) for _, tr, _ in users])
    pos["test"] = matrix([[k for k, v in te.items() if v == 1 and k not in tr] for _, tr, te in users])
    neg["test"] = matrix([[k for k, v in te.items() if v == 0 and k not in tr] for _, tr, te in users])
    total = np.array([sum(v == 1 for v in te.values()) for _, _, te in users])

    after = dict(
        users=len(users), items=len(item_ids),
        train_interactions=int(seen.nnz),
        test_interactions=int(pos["test"].nnz + neg["test"].nnz),
        eligible_users=len(users))
    stats = pd.DataFrame({"до фильтрации": before, "после": after})
    return Dataset([u for u, _, _ in users], item_ids,
                   [meta[k][0] for k in item_ids], [meta[k][1] for k in item_ids],
                   pos, neg, seen, total, stats)

"""Пользовательские кандидаты из i2i-списков, оценка выдач и финальный ранкер (LambdaRank)."""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from .attractiveness import pair_positions, user_anchors
from .metrics import bootstrap_ci, group_ndcg, ndcg_recall

SEEN = {"rank": ["history", "attr"], "valid": ["history", "attr", "rank"], "test": None}

RANKER_FEATURES = [
    "rrf_sum", "n_anchors", "share_anchors", "rel_max", "rel_sum", "rel_mean",
    "attr_max", "attr_sum", "attr_mean", "cos_als_max", "cos_gcn_max", "p_b_given_a_max",
    "log_pop", "like_rate", "user_als", "user_gcn", "user_text", "log_hist_len"]


@dataclass
class Lists:
    indptr: np.ndarray
    cand: np.ndarray
    x: np.ndarray        # признаки пар
    rrf: np.ndarray
    rel: np.ndarray
    attr: np.ndarray
    keep: np.ndarray     # прошли фильтр релевантности


def seen_items(ds, u, split):
    if split == "test":
        return ds.seen_train[u].indices
    return np.concatenate([m[s][u].indices for s in SEEN[split] for m in (ds.pos, ds.neg)])


def user_candidates(ds, lists, u, split, cfg, filtered=True):
    """Уникальные кандидаты (не более M по сумме RRF) и агрегаты по опорным объектам."""
    anchors = user_anchors(ds, u, cfg)
    idx = pair_positions(lists.indptr, anchors)
    if filtered:
        idx = idx[lists.keep[idx]]
    idx = idx[~np.isin(lists.cand[idx], seen_items(ds, u, split))]
    items, inv = np.unique(lists.cand[idx], return_inverse=True)
    n = len(items)
    rrf = np.bincount(inv, lists.rrf[idx], n)
    top = np.argsort(-rrf, kind="stable")[:cfg.M]
    count = np.bincount(inv, minlength=n)
    agg = dict(rrf_sum=rrf, n_anchors=count, share_anchors=count / max(len(anchors), 1))
    for name, v in (("rel", lists.rel), ("attr", lists.attr)):
        mx = np.zeros(n)
        np.maximum.at(mx, inv, v[idx])
        total = np.bincount(inv, v[idx], n)
        agg.update({f"{name}_max": mx, f"{name}_sum": total, f"{name}_mean": total / np.maximum(count, 1)})
    # столбцы PairFeaturizer: 0 cos_als, 1 cos_gcn, 4 p_b_given_a
    for name, col in (("cos_als_max", 0), ("cos_gcn_max", 1), ("p_b_given_a_max", 4)):
        mx = np.full(n, -1.0)
        np.maximum.at(mx, inv, lists.x[idx, col])
        agg[name] = mx
    return items[top], {k: v[top] for k, v in agg.items()}


class Ranker:
    def __init__(self, ds, featurizer, encoder, cfg):
        from sklearn.preprocessing import normalize
        self.ds, self.f, self.cfg = ds, featurizer, cfg
        self.emb = [normalize(e).astype(np.float32) for e in (featurizer.als, featurizer.gcn, encoder)]
        self.model = None

    def matrix(self, u, items, agg):
        hist = self.ds.pos["history"][u].indices
        cols = dict(agg)
        cols["log_pop"] = np.log1p(self.f.pop[items])
        cols["like_rate"] = self.f.like_rate[items]
        for name, e in zip(("user_als", "user_gcn", "user_text"), self.emb):
            profile = e[hist].mean(0) if len(hist) else np.zeros(e.shape[1], np.float32)
            cols[name] = e[items] @ (profile / (np.linalg.norm(profile) + 1e-9))
        cols["log_hist_len"] = np.full(len(items), np.log1p(len(hist)))
        return np.column_stack([cols[c] for c in RANKER_FEATURES]).astype(np.float32)

    def _dataset(self, lists, split, n_neg=100):
        xs, ys, groups = [], [], []
        for u in range(self.ds.n_users):
            items, agg = user_candidates(self.ds, lists, u, split, self.cfg)
            if split == "rank":      # будущая валидация не должна стать негативом
                m = ~np.isin(items, np.r_[self.ds.pos["valid"][u].indices, self.ds.neg["valid"][u].indices])
                items, agg = items[m], {k: v[m] for k, v in agg.items()}
            y = np.isin(items, self.ds.pos[split][u].indices).astype(int)
            if y.sum() == 0:
                continue
            rng = np.random.default_rng([self.cfg.seed, u, 7])
            neg = np.flatnonzero(y == 0)
            sel = np.r_[np.flatnonzero(y), rng.choice(neg, min(n_neg, len(neg)), replace=False)]
            rng.shuffle(sel)
            xs.append(self.matrix(u, items[sel], {k: v[sel] for k, v in agg.items()}))
            ys.append(y[sel])
            groups.append(len(sel))
        return lgb.Dataset(np.vstack(xs), np.concatenate(ys), group=groups,
                           feature_name=RANKER_FEATURES, free_raw_data=False)

    def fit(self, lists):
        self.model = lgb.train(
            dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.03,
                 num_leaves=31, min_data_in_leaf=100, seed=self.cfg.seed,
                 deterministic=True, verbosity=-1),
            self._dataset(lists, "rank"), 1000,
            valid_sets=[self._dataset(lists, "valid")],
            callbacks=[lgb.early_stopping(50, verbose=False)])
        return self


def recall_at_m(ds, lists, split, cfg, filtered):
    vals = []
    for u in range(ds.n_users):
        target = ds.pos[split][u].indices
        if len(target) == 0:
            continue
        items, _ = user_candidates(ds, lists, u, split, cfg, filtered)
        vals.append(np.isin(target, items).mean())
    return float(np.mean(vals))


def popular_items(pop, seen, k):
    order = np.argsort(-pop, kind="stable")[:k + len(seen)]
    return order[~np.isin(order, seen)][:k]


def recommend(method, ds, lists, featurizer, ranker, u, split, cfg, k=10):
    """method: popularity | ranker | (rel|attr, sum|max, фильтровать ли)."""
    if method == "popularity":
        return popular_items(featurizer.pop, seen_items(ds, u, split), k)
    if method == "ranker":
        items, agg = user_candidates(ds, lists, u, split, cfg)
        if len(items) == 0:
            return items
        score = ranker.model.predict(ranker.matrix(u, items, agg))
    else:
        name, how, filtered = method
        items, agg = user_candidates(ds, lists, u, split, cfg, filtered)
        score = agg[f"{name}_{how}"]
    return items[np.argsort(-score, kind="stable")[:k]]


def evaluate(methods, ds, lists, featurizer, ranker, split, cfg, users=None):
    """NDCG@10 и Recall@10 на одних и тех же пользователях для всех вариантов."""
    res = {name: [] for name in methods}
    examples = {}
    users = range(ds.n_users) if users is None else users
    for u in users:
        target = set(ds.pos[split][u].indices.tolist())
        if not target:
            continue
        for name, method in methods.items():
            recs = recommend(method, ds, lists, featurizer, ranker, u, split, cfg)
            res[name].append(ndcg_recall(recs.tolist(), target))
            if len(examples) < 3 or u in examples:
                examples.setdefault(u, {})[name] = recs
    rows = {}
    for name, v in res.items():
        v = np.array(v)
        lo, hi = bootstrap_ci(v[:, 0], cfg.seed)
        rows[name] = {"NDCG@10": v[:, 0].mean(), "95% CI": f"[{lo:.4f}, {hi:.4f}]",
                      "Recall@10": v[:, 1].mean(), "пользователей": len(v)}
    return pd.DataFrame(rows).T, examples


def anchor_group_ndcg(ds, lists, split, cfg):
    """Один набор пар (после фильтра) в трёх порядках внутри «пользователь — опорный объект»."""
    res = {"релевантность": [], "аттрактивность": [], "случайный": []}
    lab = np.full(ds.n_items, -1, np.int8)
    rng = np.random.default_rng(cfg.seed)
    for u in range(ds.n_users):
        p, n = ds.pos[split][u].indices, ds.neg[split][u].indices
        if len(p) == 0 or len(n) == 0:
            continue
        lab[p], lab[n] = 1, 0
        for a in user_anchors(ds, u, cfg):
            idx = np.arange(lists.indptr[a], lists.indptr[a + 1])
            idx = idx[lists.keep[idx]]
            y = lab[lists.cand[idx]]
            idx, y = idx[y >= 0], y[y >= 0].astype(float)
            if 0 < y.sum() < len(y):   # иначе порядок не влияет на метрику
                res["релевантность"].append(group_ndcg(y, lists.rel[idx]))
                res["аттрактивность"].append(group_ndcg(y, lists.attr[idx]))
                res["случайный"].append(group_ndcg(y, rng.random(len(y))))
        lab[p], lab[n] = -1, -1
    return pd.DataFrame({k: {"NDCG@10": np.mean(v) if v else np.nan, "групп": len(v)}
                         for k, v in res.items()}).T

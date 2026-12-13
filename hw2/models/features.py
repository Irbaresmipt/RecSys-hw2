"""Признаки пар «объект — кандидат». Считаются только по history."""
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize


def _pair_values(m, a, b):
    return np.asarray(m[a, b], np.float32).ravel()


def cosine_dense(emb, a, b, chunk=500_000):
    e = normalize(emb).astype(np.float32)
    return np.concatenate([np.einsum("ij,ij->i", e[a[s:s + chunk]], e[b[s:s + chunk]])
                           for s in range(0, len(a), chunk)])


def cosine_sparse(x, a, b, chunk=200_000):
    return np.concatenate([
        np.asarray(x[a[s:s + chunk]].multiply(x[b[s:s + chunk]]).sum(1), np.float32).ravel()
        for s in range(0, len(a), chunk)])


class PairFeaturizer:
    BEHAVIOUR = ["cos_als", "cos_gcn", "log_co_like", "jaccard", "p_b_given_a", "lift",
                 "like_rate_after_a", "log_pop_a", "log_pop_b", "like_rate_b"]
    RELEVANCE = BEHAVIOUR + ["title_char_cos", "title_len_ratio"]

    def __init__(self, ds, als, gcn, title_x):
        likes, dislikes = ds.pos["history"], ds.neg["history"]
        self.als, self.gcn, self.title_x = als, gcn, title_x
        self.n_users = ds.n_users
        self.co = (likes.T @ likes).tocsr()                 # понравились оба
        self.co_dis = (likes.T @ dislikes).tocsr()          # a понравился, b нет
        self.pop = np.asarray(likes.sum(0), np.float32).ravel()
        neg = np.asarray(dislikes.sum(0), np.float32).ravel()
        self.global_rate = self.pop.sum() / max(self.pop.sum() + neg.sum(), 1)
        self.like_rate = (self.pop + 10 * self.global_rate) / (self.pop + neg + 10)
        self.title_len = np.array([len(t) + 1 for t in ds.titles], np.float32)

    def __call__(self, a, b, chunk=500_000):
        out = []
        for s in range(0, len(a), chunk):
            i, j = a[s:s + chunk], b[s:s + chunk]
            co, dis = _pair_values(self.co, i, j), _pair_values(self.co_dis, i, j)
            pa, pb = self.pop[i], self.pop[j]
            out.append(np.column_stack([
                cosine_dense(self.als, i, j), cosine_dense(self.gcn, i, j), np.log1p(co),
                co / np.maximum(pa + pb - co, 1), co / np.maximum(pa, 1),
                co * self.n_users / np.maximum(pa * pb, 1),
                (co + 10 * self.like_rate[j]) / (co + dis + 10),
                np.log1p(pa), np.log1p(pb), self.like_rate[j],
                cosine_sparse(self.title_x, i, j),
                np.minimum(self.title_len[i], self.title_len[j])
                / np.maximum(self.title_len[i], self.title_len[j]),
            ]).astype(np.float32))
        return np.vstack(out)

"""Генераторы i2i-списков: co-occurrence, ALS, LightGCN, контентный (энкодер)."""
import numpy as np
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from sklearn.preprocessing import normalize

SOURCES = ("cooc", "als", "lightgcn", "content")


def _topk_rows(scores, k):
    k = min(k, scores.shape[1] - 1)
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, idx, 1), axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1)


def neighbours_dense(emb, k, block=1024):
    emb = normalize(emb).astype(np.float32)
    out = []
    for s in range(0, len(emb), block):
        sim = emb[s:s + block] @ emb.T
        sim[np.arange(len(sim)), np.arange(s, s + len(sim))] = -np.inf
        out.append(_topk_rows(sim, k))
    return np.vstack(out)


def neighbours_cooc(likes, k, block=1024):
    x = normalize(likes.tocsc(), axis=0).tocsr()
    out = []
    for s in range(0, x.shape[1], block):
        sim = (x[:, s:s + block].T @ x).toarray()
        sim[np.arange(len(sim)), np.arange(s, s + len(sim))] = -1
        top = _topk_rows(sim, k)
        top[np.take_along_axis(sim, top, 1) <= 0] = -1   # без пересечения — не сосед
        out.append(top)
    return np.vstack(out)


def fit_als(likes, cfg):
    model = AlternatingLeastSquares(
        factors=cfg.als_factors, regularization=cfg.als_reg, iterations=cfg.als_iters,
        random_state=cfg.seed, num_threads=0)
    model.fit((likes * cfg.als_alpha).tocsr(), show_progress=False)
    return np.asarray(model.item_factors if not hasattr(model.item_factors, "to_numpy")
                      else model.item_factors.to_numpy(), np.float32)


def fit_lightgcn(likes, cfg, verbose=True):
    """LightGCN на графе «пользователь — понравившийся объект», BPR-loss."""
    import torch

    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_u, n_i = likes.shape
    adj = sp.bmat([[None, likes], [likes.T, None]], format="csr")
    deg = np.asarray(adj.sum(1)).ravel()
    d = sp.diags(np.where(deg > 0, deg, 1) ** -0.5)
    a = (d @ adj @ d).tocoo()
    graph = torch.sparse_coo_tensor(
        np.vstack([a.row, a.col]), a.data.astype(np.float32), a.shape).coalesce().to(device)

    emb = torch.nn.Parameter(torch.randn(n_u + n_i, cfg.gcn_dim, device=device) * 0.1)
    opt = torch.optim.Adam([emb], lr=cfg.gcn_lr)

    def propagate():
        layer, total = emb, emb
        for _ in range(cfg.gcn_layers):
            layer = torch.sparse.mm(graph, layer)
            total = total + layer
        return total / (cfg.gcn_layers + 1)

    coo = likes.tocoo()
    users = torch.tensor(coo.row, dtype=torch.long)
    items = torch.tensor(coo.col, dtype=torch.long) + n_u
    gen = torch.Generator().manual_seed(cfg.seed)
    for epoch in range(cfg.gcn_epochs):
        losses = []
        for batch in torch.randperm(len(users), generator=gen).split(cfg.gcn_batch):
            u, i = users[batch].to(device), items[batch].to(device)
            j = torch.randint(n_i, (len(batch),), generator=gen).to(device) + n_u
            z = propagate()
            diff = (z[u] * (z[i] - z[j])).sum(1)
            reg = (emb[u] ** 2 + emb[i] ** 2 + emb[j] ** 2).sum() / len(batch)
            loss = torch.nn.functional.softplus(-diff).mean() + cfg.gcn_reg * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if verbose:
            print(f"LightGCN epoch {epoch + 1}/{cfg.gcn_epochs}: BPR {np.mean(losses):.4f}")
    with torch.no_grad():
        return propagate()[n_u:].cpu().numpy()


def merge_candidates(neigh):
    """Объединение списков источников.

    Возвращает indptr, cand, rrf (ретривальный скор) и принадлежность источникам.
    """
    n = len(next(iter(neigh.values())))
    indptr, cands, rrfs, flags = [0], [], [], []
    for a in range(n):
        ids = np.concatenate([neigh[s][a] for s in SOURCES])
        src = np.concatenate([np.full(len(neigh[s][a]), k) for k, s in enumerate(SOURCES)])
        rank = np.concatenate([np.arange(len(neigh[s][a])) for s in SOURCES])
        keep = (ids >= 0) & (ids != a)
        uniq, inv = np.unique(ids[keep], return_inverse=True)
        f = np.zeros((len(uniq), len(SOURCES)), np.float32)
        f[inv, src[keep]] = 1
        cands.append(uniq)
        rrfs.append(np.bincount(inv, weights=1 / (60 + rank[keep]), minlength=len(uniq)))
        flags.append(f)
        indptr.append(indptr[-1] + len(uniq))
    return (np.array(indptr), np.concatenate(cands).astype(np.int32),
            np.concatenate(rrfs).astype(np.float32), np.vstack(flags))

"""Искусственный архив того же вида для проверки кода. Результаты на нём ничего не значат.

python -m models.synthetic data_synth
"""
import gzip
import json
import os
import sys

import numpy as np


def generate(out, n_users=800, n_items=600, n_topics=8, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    topic = rng.integers(n_topics, size=n_items)
    quality = rng.normal(0, 1, n_items)
    vocab = [[f"тема{t}слово{i}" for i in range(40)] for t in range(n_topics)]
    with gzip.open(f"{out}/item_meta.gz", "wt", encoding="utf-8") as f:
        for i, t in enumerate(topic):
            words = list(rng.choice(vocab[t], 20))
            f.write(json.dumps({"itemId": str(i), "title": " ".join(words[:4]),
                                "content": " ".join(words)}, ensure_ascii=False) + "\n")
    with gzip.open(f"{out}/user_ratings.gz", "wt", encoding="utf-8") as f:
        for u in range(n_users):
            taste = rng.dirichlet(np.ones(n_topics) * 0.3)
            p = taste[topic] * np.exp(0.5 * quality)
            items = rng.choice(n_items, 150, replace=False, p=p / p.sum())
            like_p = 1 / (1 + np.exp(-(8 * taste[topic[items]] + quality[items] - 1)))
            r = {str(i): int(rng.random() < q) for i, q in zip(items, like_p)}
            keys = list(r)
            f.write(json.dumps({"userId": u, "trainRatings": {k: r[k] for k in keys[:120]},
                                "testRatings": {k: r[k] for k in keys[120:]}}) + "\n")


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else "data_synth")

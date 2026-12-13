"""Текстовые представления объектов."""
import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def _stem(s):
    # грубая нормализация русской морфологии: префикс слова длиной 6
    return " ".join(w[:6] for w in re.findall(r"[a-zа-я0-9]{3,}", s.lower().replace("ё", "е")))


def lexical_matrix(ds, cfg):
    docs = [_stem(f"{t} {x[:cfg.max_text_chars]}") for t, x in zip(ds.titles, ds.texts)]
    return TfidfVectorizer(max_df=0.2, min_df=2, sublinear_tf=True,
                           max_features=200_000, dtype=np.float32).fit_transform(docs)


def title_char_matrix(ds):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2,
                           max_features=100_000, dtype=np.float32).fit_transform(ds.titles)


def encoder_embeddings(ds, cfg, lexical):
    if cfg.encoder_name == "lsa":   # без скачивания моделей, только для проверки кода
        dim = min(64, lexical.shape[1] - 1)
        return normalize(TruncatedSVD(dim, random_state=cfg.seed).fit_transform(lexical)).astype(np.float32)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(cfg.encoder_name)
    prefix = "query: " if "e5" in cfg.encoder_name else ""
    docs = [f"{prefix}{t}. {x[:cfg.max_text_chars]}" for t, x in zip(ds.titles, ds.texts)]
    return model.encode(docs, batch_size=64, normalize_embeddings=True,
                        show_progress_bar=True).astype(np.float32)

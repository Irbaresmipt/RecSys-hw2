from dataclasses import dataclass, asdict


@dataclass
class Config:
    data_dir: str = "data"
    seed: int = 42
    # подвыборка
    n_users: int = 10_000          # 0 = все пользователи
    min_train_pos: int = 20        # отбор только по trainRatings
    min_item_count: int = 20       # взаимодействий в истории, чтобы объект попал в каталог
    # доли trainRatings: history / attr / rank / valid (остаток)
    frac_history: float = 0.60
    frac_attr: float = 0.15
    frac_rank: float = 0.10
    # генераторы кандидатов
    top_k: int = 40                # соседей от каждого генератора
    als_factors: int = 64
    als_iters: int = 15
    als_reg: float = 0.05
    als_alpha: float = 20.0
    gcn_dim: int = 64
    gcn_layers: int = 3
    gcn_epochs: int = 20
    gcn_batch: int = 8192
    gcn_lr: float = 5e-3
    gcn_reg: float = 1e-4
    # текст
    encoder_name: str = "intfloat/multilingual-e5-small"  # "lsa" только для smoke-теста
    max_text_chars: int = 1000
    # релевантность
    n_label_pairs: int = 300_000
    # пользовательские кандидаты
    max_anchors: int = 50
    M: int = 500
    recall_retention: float = 0.95  # какую долю Recall@M обязан сохранить фильтр

    def to_dict(self):
        return asdict(self)

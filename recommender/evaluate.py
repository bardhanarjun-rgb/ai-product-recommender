"""Offline evaluation: hold out each user's liked items and measure ranking quality."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import HybridRecommender


def train_test_split_by_user(ratings: pd.DataFrame, test_frac: float = 0.2,
                             min_ratings: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    test_idx = []
    for _, g in ratings.groupby("user_id"):
        if len(g) < min_ratings:
            continue
        n_test = max(1, int(len(g) * test_frac))
        test_idx.extend(rng.choice(g.index, size=n_test, replace=False))
    test = ratings.loc[test_idx]
    train = ratings.drop(index=test_idx)
    return train, test


def _metrics(ranked: list, relevant: set, k: int):
    hits = [1 if p in relevant else 0 for p in ranked[:k]]
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant)
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return precision, recall, dcg / idcg if idcg else 0.0


def evaluate(products: pd.DataFrame, ratings: pd.DataFrame, k: int = 10,
             alpha: float = 0.5, max_users: int = 300, seed: int = 0) -> pd.DataFrame:
    """Compare popularity, content-only, CF-only and hybrid on held-out likes
    (rating >= 4). Returns precision@k, recall@k, NDCG@k and catalog coverage."""
    train, test = train_test_split_by_user(ratings, seed=seed)
    model = HybridRecommender(alpha=alpha).fit(products, train)
    liked_test = test[test["rating"] >= 4].groupby("user_id")["product_id"].apply(set)
    users = liked_test.index.to_numpy()
    if len(users) > max_users:
        users = np.random.default_rng(seed).choice(users, max_users, replace=False)

    variants = {"Popularity": None, "Content-based": 0.0, "Collaborative (SVD)": 1.0,
                f"Hybrid (α={alpha})": alpha}
    rows = []
    for name, a in variants.items():
        p_sum = r_sum = n_sum = 0.0
        shown = set()
        for u in users:
            history = model.user_history(u)
            if a is None:
                scores = model.popularity.score_all().copy()
                for p in history:
                    scores[model.index_[p]] = -np.inf
                ranked = list(model.product_ids[np.argsort(-scores)[:k]])
            elif a == 1.0:
                scores = model.cf.predict_user(u).copy()
                for p in history:
                    scores[model.index_[p]] = -np.inf
                ranked = list(model.product_ids[np.argsort(-scores)[:k]])
            else:
                ranked = [r.product_id for r in model.recommend(user_id=u, k=k, alpha=a)]
            p, r, n = _metrics(ranked, liked_test[u], k)
            p_sum, r_sum, n_sum = p_sum + p, r_sum + r, n_sum + n
            shown.update(ranked)
        rows.append({
            "Model": name,
            f"Precision@{k}": p_sum / len(users),
            f"Recall@{k}": r_sum / len(users),
            f"NDCG@{k}": n_sum / len(users),
            "Catalog coverage": len(shown) / len(products),
        })
    return pd.DataFrame(rows)

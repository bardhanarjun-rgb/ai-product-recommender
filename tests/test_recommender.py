import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recommender import (  # noqa: E402
    HybridRecommender, format_inr, generate_products, generate_ratings)
from recommender.evaluate import evaluate  # noqa: E402


@pytest.fixture(scope="module")
def data():
    products = generate_products(seed=1)
    ratings = generate_ratings(products, n_users=150, seed=2)
    return products, ratings


@pytest.fixture(scope="module")
def model(data):
    return HybridRecommender().fit(*data)


def test_data_shape(data):
    products, ratings = data
    assert products["product_id"].is_unique
    assert (products["mrp"] >= products["price"]).all()
    assert products["price"].astype(int).astype(str).str.endswith("9").all()  # ₹x99-style pricing
    assert ratings["rating"].between(1, 5).all()
    assert set(ratings["product_id"]) <= set(products["product_id"])


def test_recommend_excludes_already_rated(model, data):
    _, ratings = data
    user = int(ratings["user_id"].iloc[0])
    recs = model.recommend(user_id=user, k=10)
    assert len(recs) == 10
    assert not {r.product_id for r in recs} & set(model.user_history(user))
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(r.reason for r in recs)


def test_filters(model, data):
    _, ratings = data
    user = int(ratings["user_id"].iloc[0])
    recs = model.recommend(user_id=user, k=5, categories=["Books"], price_range=(0, 500),
                           min_discount=10)
    assert recs
    for r in recs:
        row = model.products.iloc[model.index_[r.product_id]]
        assert row["category"] == "Books" and row["price"] <= 500 and row["discount_pct"] >= 10


def test_cold_start_and_new_user(model, data):
    products, _ = data
    assert len(model.recommend(rated={}, k=5)) == 5  # popularity fallback
    books = products[products["category"] == "Books"]["product_id"].head(3)
    recs = model.recommend(rated={int(p): 5 for p in books}, k=5, alpha=0.0)
    cats = [model.products.iloc[model.index_[r.product_id]]["category"] for r in recs]
    assert cats.count("Books") >= 3


def test_diversity_changes_results(model, data):
    _, ratings = data
    user = int(ratings["user_id"].iloc[3])
    a = [r.product_id for r in model.recommend(user_id=user, k=10, diversity=0.0)]
    b = [r.product_id for r in model.recommend(user_id=user, k=10, diversity=0.8)]
    assert len(set(b)) == 10 and a != b


def test_similar_products(model, data):
    products, _ = data
    pid = int(products["product_id"].iloc[0])
    sim = model.similar_products(pid, k=5)
    assert len(sim) == 5 and pid not in set(sim["product_id"])
    assert np.all(np.diff(sim["similarity"].to_numpy()) <= 1e-12)


def test_hybrid_beats_popularity(data):
    m = evaluate(*data, k=10, max_users=100).set_index("Model")
    hybrid = m.loc[[i for i in m.index if i.startswith("Hybrid")][0], "NDCG@10"]
    assert hybrid > m.loc["Popularity", "NDCG@10"]


def test_indian_number_format():
    assert format_inr(1299) == "₹1,299"
    assert format_inr(124999) == "₹1,24,999"
    assert format_inr(12345678) == "₹1,23,45,678"
    assert format_inr(999, symbol=False) == "999"

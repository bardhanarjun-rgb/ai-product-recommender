"""Recommendation models: popularity, content-based, collaborative, hybrid."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import normalize


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(x), np.nanmax(x)
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


class PopularityRecommender:
    """Bayesian-average rating; the cold-start fallback and baseline."""

    def fit(self, products: pd.DataFrame, ratings: pd.DataFrame, m: int = 5):
        self.product_ids = products["product_id"].to_numpy()
        stats = ratings.groupby("product_id")["rating"].agg(["mean", "count"])
        global_mean = ratings["rating"].mean() if len(ratings) else 3.0
        stats["score"] = (stats["count"] * stats["mean"] + m * global_mean) / (stats["count"] + m)
        self.scores_ = stats["score"].reindex(self.product_ids).fillna(global_mean).to_numpy()
        self.counts_ = stats["count"].reindex(self.product_ids).fillna(0).astype(int).to_numpy()
        self.means_ = stats["mean"].reindex(self.product_ids).to_numpy()
        return self

    def score_all(self) -> np.ndarray:
        return self.scores_


class ContentRecommender:
    """TF-IDF over product text; item similarity and user taste profiles."""

    def fit(self, products: pd.DataFrame):
        self.product_ids = products["product_id"].to_numpy()
        self.index_ = {pid: i for i, pid in enumerate(self.product_ids)}
        text = (
            products["name"].fillna("") + " "
            + products["category"].fillna("") + " "
            + products.get("brand", pd.Series("", index=products.index)).fillna("") + " "
            + (products.get("tags", pd.Series("", index=products.index)).fillna("") + " ") * 2
            + products.get("price_tier", pd.Series("", index=products.index)).fillna("") + " "
            + products["description"].fillna("")
        )
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          min_df=1, sublinear_tf=True,
                                          token_pattern=r"(?u)\b[\w-]{2,}\b")
        self.matrix_ = self.vectorizer.fit_transform(text)
        return self

    def similar_items(self, product_id) -> np.ndarray:
        i = self.index_[product_id]
        return linear_kernel(self.matrix_[i], self.matrix_).ravel()

    def score_for_user(self, rated: dict) -> np.ndarray:
        """rated: {product_id: rating}. Builds a taste profile weighted by
        how much each rating sits above/below the user's own average."""
        if not rated:
            return np.zeros(len(self.product_ids))
        ids = [p for p in rated if p in self.index_]
        r = np.array([rated[p] for p in ids], dtype=float)
        w = r - r.mean() if r.std() > 0 else np.ones_like(r)
        w = np.where(r >= 4, np.maximum(w, 0.5), w)  # always count strong likes
        rows = self.matrix_[[self.index_[p] for p in ids]]
        profile = np.asarray(rows.T @ w).ravel()
        norm = np.linalg.norm(profile)
        if norm == 0:
            return np.zeros(len(self.product_ids))
        return np.asarray(self.matrix_ @ (profile / norm)).ravel()


class CollaborativeRecommender:
    """Matrix factorization (truncated SVD) of the user-item rating matrix,
    plus item-item similarity on the learned item factors.

    Ratings are factorized as-is (not mean-centred) so the model learns both
    *what* people choose to buy and *how much* they like it, which ranks far
    better for top-N recommendation than predicting centred ratings.
    Scores are relevance scores, not star ratings.
    """

    def __init__(self, n_factors: int = 12, random_state: int = 0):
        self.n_factors = n_factors
        self.random_state = random_state

    def fit(self, products: pd.DataFrame, ratings: pd.DataFrame):
        self.product_ids = products["product_id"].to_numpy()
        self.item_index_ = {pid: i for i, pid in enumerate(self.product_ids)}
        self.user_ids = np.sort(ratings["user_id"].unique())
        self.user_index_ = {u: i for i, u in enumerate(self.user_ids)}
        self.global_mean_ = ratings["rating"].mean()
        self.user_means_ = ratings.groupby("user_id")["rating"].mean().reindex(self.user_ids).to_numpy()

        u = ratings["user_id"].map(self.user_index_).to_numpy()
        i = ratings["product_id"].map(self.item_index_).to_numpy()
        values = ratings["rating"].to_numpy(dtype=float)
        R = csr_matrix((values, (u, i)), shape=(len(self.user_ids), len(self.product_ids)))
        k = max(2, min(self.n_factors, min(R.shape) - 1))
        self.svd_ = TruncatedSVD(n_components=k, random_state=self.random_state)
        self.user_factors_ = self.svd_.fit_transform(R)
        self.item_factors_ = self.svd_.components_.T
        self.item_norm_ = normalize(self.item_factors_)
        return self

    def has_user(self, user_id) -> bool:
        return user_id in self.user_index_

    def predict_user(self, user_id) -> np.ndarray:
        """Relevance score for every product (higher = better match)."""
        ui = self.user_index_[user_id]
        return self.user_factors_[ui] @ self.item_factors_.T

    def fold_in(self, rated: dict) -> np.ndarray:
        """Score products for a user not in the training set (e.g. a new
        visitor who rated a few items) by projecting them into factor space."""
        vec = np.zeros(len(self.product_ids))
        for p, r in rated.items():
            if p in self.item_index_:
                vec[self.item_index_[p]] = r
        user_f = self.svd_.transform(vec.reshape(1, -1))[0]
        return user_f @ self.item_factors_.T

    def similar_items(self, product_id) -> np.ndarray:
        i = self.item_index_[product_id]
        return self.item_norm_ @ self.item_norm_[i]


@dataclass
class Recommendation:
    product_id: int
    score: float
    content_score: float
    cf_score: float
    reason: str


class HybridRecommender:
    """Blends collaborative and content-based scores.

    final = alpha * CF + (1 - alpha) * content   (each min-max scaled)
    A small popularity prior breaks ties, and users with few ratings
    automatically lean more on content (cold-start handling).
    """

    def __init__(self, alpha: float = 0.5, n_factors: int = 12):
        self.alpha = alpha
        self.n_factors = n_factors

    def fit(self, products: pd.DataFrame, ratings: pd.DataFrame):
        self.products = products.reset_index(drop=True)
        self.ratings = ratings
        self.product_ids = self.products["product_id"].to_numpy()
        self.index_ = {pid: i for i, pid in enumerate(self.product_ids)}
        self.popularity = PopularityRecommender().fit(self.products, ratings)
        self.content = ContentRecommender().fit(self.products)
        self.cf = CollaborativeRecommender(self.n_factors).fit(self.products, ratings)
        self.user_history_ = {
            u: dict(zip(g["product_id"], g["rating"])) for u, g in ratings.groupby("user_id")
        }
        return self

    # ---------- user recommendations ----------
    def user_history(self, user_id) -> dict:
        return self.user_history_.get(user_id, {})

    def _scores(self, rated: dict, user_id=None, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        content = self.content.score_for_user(rated)
        if user_id is not None and self.cf.has_user(user_id):
            cf = self.cf.predict_user(user_id)
        else:
            cf = self.cf.fold_in(rated)
        # Trust CF less for users with very few ratings
        n = len(rated)
        eff_alpha = alpha * min(1.0, n / 10) if n else 0.0
        pop = _minmax(self.popularity.score_all())
        if n == 0:
            final = pop
        else:
            final = eff_alpha * _minmax(cf) + (1 - eff_alpha) * _minmax(content) + 0.05 * pop
        return final, content, cf

    def recommend(self, user_id=None, rated: dict | None = None, k: int = 10,
                  alpha: float | None = None, categories: list[str] | None = None,
                  price_range: tuple[float, float] | None = None,
                  min_discount: int = 0,
                  diversity: float = 0.0, exclude_rated: bool = True) -> list[Recommendation]:
        if rated is None:
            rated = self.user_history(user_id)
        final, content, cf = self._scores(rated, user_id, alpha)

        mask = np.ones(len(self.product_ids), dtype=bool)
        if exclude_rated:
            for p in rated:
                if p in self.index_:
                    mask[self.index_[p]] = False
        if categories:
            mask &= self.products["category"].isin(categories).to_numpy()
        if price_range:
            price = self.products["price"].to_numpy()
            mask &= (price >= price_range[0]) & (price <= price_range[1])
        if min_discount and "discount_pct" in self.products:
            mask &= self.products["discount_pct"].to_numpy() >= min_discount

        candidates = np.where(mask)[0]
        if len(candidates) == 0:
            return []
        picked = self._rerank(candidates, final, k, diversity)
        liked = [p for p, r in sorted(rated.items(), key=lambda x: -x[1]) if r >= 4]
        return [
            Recommendation(
                product_id=int(self.product_ids[i]),
                score=float(final[i]),
                content_score=float(content[i]),
                cf_score=float(cf[i]),
                reason=self._explain(i, liked, cf[i]),
            )
            for i in picked
        ]

    def _rerank(self, candidates, scores, k, diversity):
        """Maximal Marginal Relevance: trade relevance for variety."""
        order = candidates[np.argsort(-scores[candidates])]
        if diversity <= 0:
            return order[:k]
        pool = list(order[: max(k * 5, 50)])
        sims = linear_kernel(self.content.matrix_[pool], self.content.matrix_[pool])
        rel = _minmax(scores[pool])
        chosen = [0]
        while len(chosen) < min(k, len(pool)):
            best, best_val = None, -np.inf
            for j in range(len(pool)):
                if j in chosen:
                    continue
                val = (1 - diversity) * rel[j] - diversity * sims[j, chosen].max()
                if val > best_val:
                    best, best_val = j, val
            chosen.append(best)
        return np.array([pool[j] for j in chosen])

    def _explain(self, i, liked, cf_pred) -> str:
        if liked:
            liked_idx = [self.index_[p] for p in liked[:15] if p in self.index_]
            sims = linear_kernel(self.content.matrix_[i], self.content.matrix_[liked_idx]).ravel()
            j = int(np.argmax(sims))
            if sims[j] > 0.15:
                return f"Because you liked {self.products.iloc[liked_idx[j]]['name']}"
        if liked and cf_pred > 0:
            return "Shoppers with similar taste rate this highly"
        if not liked:
            return "Popular and highly rated"
        return f"Matches your interest in {self.products.iloc[i]['category']}"

    # ---------- item-to-item ----------
    def similar_products(self, product_id, k: int = 8, alpha: float | None = None) -> pd.DataFrame:
        alpha = self.alpha if alpha is None else alpha
        content = self.content.similar_items(product_id)
        cf = self.cf.similar_items(product_id)
        score = alpha * _minmax(cf) + (1 - alpha) * _minmax(content)
        score[self.index_[product_id]] = -np.inf
        top = np.argsort(-score)[:k]
        out = self.products.iloc[top].copy()
        out["similarity"] = score[top]
        out["content_similarity"] = content[top]
        out["also_bought_similarity"] = cf[top]
        return out

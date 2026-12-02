"""Streamlit front end for the AI Product Recommender.

Run locally:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from recommender import HybridRecommender, load_data
from recommender.evaluate import evaluate

st.set_page_config(page_title="AI Product Recommender", page_icon="🛍️", layout="wide")

CATEGORY_ICONS = {
    "Electronics": "🎧", "Books": "📚", "Home & Kitchen": "🏠",
    "Sports & Outdoors": "🏕️", "Beauty & Personal Care": "🧴", "Fashion": "👟",
}


@st.cache_resource(show_spinner="Training models…")
def get_model():
    products, ratings = load_data()
    return HybridRecommender().fit(products, ratings), products, ratings


@st.cache_data(show_spinner="Running offline evaluation…")
def get_metrics(alpha: float, k: int):
    products, ratings = load_data()
    return evaluate(products, ratings, k=k, alpha=alpha)


model, products, ratings = get_model()
by_id = products.set_index("product_id")


def product_card(pid, subtitle=None, extra=None):
    p = by_id.loc[pid]
    icon = CATEGORY_ICONS.get(p["category"], "🛒")
    with st.container(border=True):
        st.markdown(f"#### {icon} {p['name']}")
        st.caption(f"{p['category']} · {p.get('brand', '')} · **${p['price']:.2f}**")
        if pid in model.popularity.product_ids:
            i = model.index_[pid]
            n = model.popularity.counts_[i]
            if n:
                st.caption(f"⭐ {model.popularity.means_[i]:.1f} avg from {n} ratings")
        if subtitle:
            st.markdown(f"💡 _{subtitle}_")
        if extra:
            st.progress(min(max(extra, 0.0), 1.0), text=f"Match {extra:.0%}")


def show_grid(items, cols=3):
    columns = st.columns(cols)
    for n, item in enumerate(items):
        with columns[n % cols]:
            product_card(**item)


# ---------------- Sidebar ----------------
st.sidebar.title("🛍️ AI Product Recommender")
st.sidebar.caption("Hybrid of content-based filtering (TF-IDF) and "
                   "collaborative filtering (matrix factorization).")
mode = st.sidebar.radio("Mode", [
    "👤 Recommend for a shopper",
    "✨ New visitor (cold start)",
    "🔗 Similar products",
    "📊 Model evaluation",
    "📦 Browse catalog",
])
st.sidebar.divider()
st.sidebar.subheader("Tuning")
alpha = st.sidebar.slider("Collaborative ↔ Content blend (α)", 0.0, 1.0, 0.5, 0.05,
                          help="1.0 = purely 'people like you also liked'; "
                               "0.0 = purely 'similar to what you liked'.")
k = st.sidebar.slider("Number of recommendations", 3, 24, 9, 3)
diversity = st.sidebar.slider("Diversity", 0.0, 0.9, 0.2, 0.1,
                              help="Re-ranks results (MMR) so they aren't all near-duplicates.")
cats = sorted(products["category"].unique())
cat_filter = st.sidebar.multiselect("Categories", cats)
pmin, pmax = float(products["price"].min()), float(products["price"].max())
price_range = st.sidebar.slider("Price range ($)", pmin, pmax, (pmin, pmax))
st.sidebar.divider()
st.sidebar.caption(f"{len(products)} products · {ratings.user_id.nunique()} shoppers · "
                   f"{len(ratings):,} ratings")

filters = dict(k=k, alpha=alpha, diversity=diversity,
               categories=cat_filter or None, price_range=price_range)

# ---------------- Modes ----------------
if mode.startswith("👤"):
    st.title("Personalised recommendations")
    users = sorted(ratings["user_id"].unique())
    user_id = st.selectbox("Choose a shopper", users, index=0,
                           format_func=lambda u: f"Shopper #{u} "
                                                 f"({len(model.user_history(u))} ratings)")
    history = model.user_history(user_id)
    with st.expander(f"Shopper #{user_id}'s purchase & rating history", expanded=False):
        hist = (pd.DataFrame({"product_id": list(history), "rating": list(history.values())})
                .merge(products, on="product_id")
                .sort_values("rating", ascending=False))
        st.dataframe(hist[["name", "category", "price", "rating"]], hide_index=True,
                     width="stretch")
        st.bar_chart(hist.groupby("category")["rating"].count(), horizontal=True)
    recs = model.recommend(user_id=user_id, **filters)
    st.subheader("Recommended for you")
    if not recs:
        st.info("No products match the current filters.")
    show_grid([dict(pid=r.product_id, subtitle=r.reason, extra=r.score) for r in recs])

elif mode.startswith("✨"):
    st.title("New visitor — cold start")
    st.write("Rate a few products you know. The model folds you into its learned "
             "taste space instantly, no retraining needed.")
    picks = st.multiselect("Pick products you've used", products["product_id"].tolist(),
                           format_func=lambda pid: by_id.loc[pid, "name"], max_selections=10)
    rated = {}
    if picks:
        cols = st.columns(min(len(picks), 4))
        for n, pid in enumerate(picks):
            with cols[n % len(cols)]:
                rated[pid] = st.select_slider(by_id.loc[pid, "name"], options=[1, 2, 3, 4, 5],
                                              value=5, key=f"r{pid}")
    recs = model.recommend(rated=rated, **filters)
    st.subheader("Recommended for you" if rated else "Trending & top rated (rate items to personalise)")
    show_grid([dict(pid=r.product_id, subtitle=r.reason, extra=r.score) for r in recs])

elif mode.startswith("🔗"):
    st.title("Similar products")
    pid = st.selectbox("Choose a product", products["product_id"].tolist(),
                       format_func=lambda p: f"{by_id.loc[p, 'name']} — ${by_id.loc[p, 'price']:.2f}")
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Selected**")
        product_card(pid, subtitle=by_id.loc[pid, "description"])
    with right:
        sim = model.similar_products(pid, k=k, alpha=alpha)
        st.markdown("**Customers also considered**")
        show_grid([dict(pid=row.product_id,
                        subtitle=f"Text match {row.content_similarity:.0%} · "
                                 f"Co-rating match {max(row.also_bought_similarity, 0):.0%}",
                        extra=row.similarity) for row in sim.itertuples()], cols=2)

elif mode.startswith("📊"):
    st.title("How good are the recommendations?")
    st.write("We hide 20% of each shopper's ratings, train on the rest, and check how many "
             "of the hidden products they **liked** (4–5★) appear in the top-K list.")
    eval_k = st.select_slider("K", options=[5, 10, 20], value=10)
    m = get_metrics(alpha, eval_k)
    st.dataframe(m.style.format({c: "{:.3f}" for c in m.columns if c != "Model"})
                 .highlight_max(subset=[c for c in m.columns if c != "Model"], color="#d4f4dd"),
                 hide_index=True, width="stretch")
    st.bar_chart(m.set_index("Model")[[f"NDCG@{eval_k}", f"Recall@{eval_k}"]], stack=False)
    st.caption("NDCG rewards putting liked items near the top. Coverage = share of the catalog "
               "that ever gets recommended (popularity-only shows the same few items to everyone).")

else:
    st.title("Product catalog")
    view = products
    if cat_filter:
        view = view[view["category"].isin(cat_filter)]
    view = view[(view["price"] >= price_range[0]) & (view["price"] <= price_range[1])]
    q = st.text_input("Search")
    if q:
        view = view[view["name"].str.contains(q, case=False) | view["tags"].str.contains(q, case=False)]
    st.dataframe(view.drop(columns=["description"]), hide_index=True, width="stretch")

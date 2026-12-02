"""Streamlit front end for the AI Product Recommender (India edition).

Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

from recommender import HybridRecommender, format_inr, load_data, load_users
from recommender.evaluate import evaluate

st.set_page_config(page_title="AI Product Recommender", page_icon="🛍️", layout="wide")

CATEGORY_ICONS = {
    "Mobiles & Electronics": "📱", "Fashion": "👗", "Home & Kitchen": "🍳",
    "Beauty & Personal Care": "🧴", "Grocery & Gourmet": "🛒", "Books": "📚",
    "Sports & Fitness": "🏏",
}
PRICE_POINTS = [0, 250, 500, 1000, 2000, 5000, 10000, 20000, 50000]
DISCOUNTS = {"Any": 0, "10% or more": 10, "30% or more": 30, "50% or more": 50}


@st.cache_resource(show_spinner="Training models…")
def get_model():
    products, ratings = load_data()
    return HybridRecommender().fit(products, ratings), products, ratings, load_users()


@st.cache_data(show_spinner="Running offline evaluation…")
def get_metrics(alpha: float, k: int):
    products, ratings = load_data()
    return evaluate(products, ratings, k=k, alpha=alpha)


model, products, ratings, users = get_model()
by_id = products.set_index("product_id")
user_names = users.set_index("user_id") if len(users) else None
counts = pd.Series(model.popularity.counts_, index=model.product_ids)
bestseller_cut = np.percentile(counts, 90)


def shopper_label(u):
    n = len(model.user_history(u))
    if user_names is not None and u in user_names.index:
        row = user_names.loc[u]
        return f"{row['name']} from {row['city']} · {n} ratings"
    return f"Shopper #{u} · {n} ratings"


def price_line(p) -> str:
    line = f"### {format_inr(p['price'])}"
    if "mrp" in p and p["mrp"] > p["price"]:
        line += f" &nbsp;<span style='font-size:0.9rem;color:#888'><s>M.R.P. {format_inr(p['mrp'])}</s></span>"
        line += f" &nbsp;<span style='font-size:0.9rem;color:#16a34a;font-weight:600'>{int(p['discount_pct'])}% off</span>"
    return line


def product_card(pid, subtitle=None, extra=None):
    p = by_id.loc[pid]
    icon = CATEGORY_ICONS.get(p["category"], "🛍️")
    with st.container(border=True):
        if counts.get(pid, 0) >= bestseller_cut:
            st.markdown(":orange-badge[🔥 Bestseller]")
        st.markdown(f"**{icon} {p['name']}**")
        st.caption(f"{p.get('brand', '')} · {p['category']}")
        i = model.index_[pid]
        n = model.popularity.counts_[i]
        if n:
            st.markdown(f":green-badge[{model.popularity.means_[i]:.1f} ★] "
                        f"<span style='color:#888;font-size:0.85rem'>({format_inr(n, symbol=False)} ratings)</span>",
                        unsafe_allow_html=True)
        st.markdown(price_line(p), unsafe_allow_html=True)
        if subtitle:
            st.caption(f"💡 {subtitle}")
        if extra is not None:
            st.progress(min(max(extra, 0.0), 1.0), text=f"Match {extra:.0%}")


def show_grid(items, cols=3):
    columns = st.columns(cols)
    for n, item in enumerate(items):
        with columns[n % cols]:
            product_card(**item)


# ---------------- Sidebar ----------------
st.sidebar.title("🛍️ AI Product Recommender")
st.sidebar.caption("Smart recommendations for Indian shoppers, using content-based "
                   "filtering (TF-IDF) and collaborative filtering (matrix factorization).")
mode = st.sidebar.radio("Mode", [
    "👤 Recommended for you",
    "✨ New visitor",
    "🔗 Similar products",
    "🛍️ Browse catalogue",
    "📊 Model accuracy",
])
st.sidebar.divider()
st.sidebar.subheader("Customize")
alpha = st.sidebar.slider("Collaborative ↔ Content blend", 0.0, 1.0, 0.5, 0.05,
                          help="1.0 = 'shoppers like you also bought'; "
                               "0.0 = 'similar to what you liked'.")
k = st.sidebar.slider("Number of recommendations", 3, 24, 9, 3)
diversity = st.sidebar.slider("Variety", 0.0, 0.9, 0.2, 0.1,
                              help="Higher values mix in more different kinds of products.")
cats = list(CATEGORY_ICONS) if set(CATEGORY_ICONS) == set(products["category"]) \
    else sorted(products["category"].unique())
cat_filter = st.sidebar.multiselect("Categories", cats)
price_range = st.sidebar.select_slider("Price", options=PRICE_POINTS,
                                       value=(PRICE_POINTS[0], PRICE_POINTS[-1]),
                                       format_func=lambda v: format_inr(v) + ("+" if v == PRICE_POINTS[-1] else ""))
price_range = (price_range[0], np.inf if price_range[1] == PRICE_POINTS[-1] else price_range[1])
min_discount = DISCOUNTS[st.sidebar.selectbox("Discount", list(DISCOUNTS))]
st.sidebar.divider()
st.sidebar.caption(f"{format_inr(len(products), False)} products · "
                   f"{format_inr(ratings.user_id.nunique(), False)} shoppers · "
                   f"{format_inr(len(ratings), False)} ratings · prices in ₹ (INR)")

filters = dict(k=k, alpha=alpha, diversity=diversity, categories=cat_filter or None,
               price_range=price_range, min_discount=min_discount)

# ---------------- Modes ----------------
if mode.startswith("👤"):
    st.title("Recommended for you")
    shopper_ids = sorted(ratings["user_id"].unique())
    user_id = st.selectbox("Choose a shopper", shopper_ids, index=0, format_func=shopper_label)
    history = model.user_history(user_id)
    with st.expander("Previously bought and rated", expanded=False):
        hist = (pd.DataFrame({"product_id": list(history), "rating": list(history.values())})
                .merge(products, on="product_id")
                .sort_values("rating", ascending=False))
        hist["Price"] = hist["price"].map(format_inr)
        hist["Your rating"] = hist["rating"].map(lambda r: "★" * r)
        st.dataframe(hist[["name", "category", "Price", "Your rating"]]
                     .rename(columns={"name": "Product", "category": "Category"}),
                     hide_index=True, width="stretch")
    recs = model.recommend(user_id=user_id, **filters)
    if not recs:
        st.info("No products match these filters. Try widening the price or discount.")
    show_grid([dict(pid=r.product_id, subtitle=r.reason, extra=r.score) for r in recs])

elif mode.startswith("✨"):
    st.title("New here? Tell us what you like")
    st.write("Pick a few products you've bought or liked and rate them. Recommendations "
             "update instantly, with no sign-up or purchase history needed.")
    picks = st.multiselect("Products you've used", products["product_id"].tolist(),
                           format_func=lambda pid: f"{by_id.loc[pid, 'name']} ({format_inr(by_id.loc[pid, 'price'])})",
                           max_selections=10, placeholder="Search e.g. kurta, pressure cooker, cricket bat")
    rated = {}
    if picks:
        cols = st.columns(min(len(picks), 4))
        for n, pid in enumerate(picks):
            with cols[n % len(cols)]:
                rated[pid] = st.select_slider(by_id.loc[pid, "name"], options=[1, 2, 3, 4, 5],
                                              value=5, key=f"r{pid}",
                                              format_func=lambda r: "★" * r)
    st.subheader("Picked for you" if rated else "Trending now · top rated across India")
    recs = model.recommend(rated=rated, **filters)
    show_grid([dict(pid=r.product_id, subtitle=r.reason, extra=r.score) for r in recs])

elif mode.startswith("🔗"):
    st.title("Similar products")
    pid = st.selectbox("Choose a product", products["product_id"].tolist(),
                       format_func=lambda p: f"{by_id.loc[p, 'name']} · {format_inr(by_id.loc[p, 'price'])}")
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**You're viewing**")
        product_card(pid, subtitle=by_id.loc[pid, "description"])
    with right:
        st.markdown("**Customers who viewed this also viewed**")
        sim = model.similar_products(pid, k=k, alpha=alpha)
        show_grid([dict(pid=row.product_id,
                        subtitle=f"Product match {row.content_similarity:.0%} · "
                                 f"Bought together by similar shoppers {max(row.also_bought_similarity, 0):.0%}",
                        extra=row.similarity) for row in sim.itertuples()], cols=2)

elif mode.startswith("🛍️"):
    st.title("Browse catalogue")
    c1, c2 = st.columns([3, 1])
    q = c1.text_input("Search", placeholder="Search for products, brands and more")
    sort = c2.selectbox("Sort by", ["Popularity", "Price: Low to High", "Price: High to Low",
                                    "Discount", "Customer rating"])
    view = products.copy()
    view["rating"] = model.popularity.means_
    view["ratings"] = model.popularity.counts_
    if cat_filter:
        view = view[view["category"].isin(cat_filter)]
    view = view[(view["price"] >= price_range[0]) & (view["price"] <= price_range[1])
                & (view["discount_pct"] >= min_discount)]
    if q:
        hit = (view["name"].str.contains(q, case=False) | view["tags"].str.contains(q, case=False)
               | view["brand"].str.contains(q, case=False))
        view = view[hit]
    order = {"Popularity": ("ratings", False), "Price: Low to High": ("price", True),
             "Price: High to Low": ("price", False), "Discount": ("discount_pct", False),
             "Customer rating": ("rating", False)}[sort]
    view = view.sort_values(order[0], ascending=order[1])
    st.caption(f"Showing {format_inr(len(view), False)} products")
    table = pd.DataFrame({
        "Product": view["name"], "Brand": view["brand"], "Category": view["category"],
        "Price": view["price"].map(format_inr), "M.R.P.": view["mrp"].map(format_inr),
        "Discount": view["discount_pct"].map(lambda d: f"{d}% off" if d else "—"),
        "Rating": view["rating"].map(lambda r: f"{r:.1f} ★" if r == r else "—"),
        "Ratings": view["ratings"].map(lambda n: format_inr(n, False)),
    })
    st.dataframe(table, hide_index=True, width="stretch", height=600)

else:
    st.title("How accurate are the recommendations?")
    st.write("We hide 20% of each shopper's ratings, train on the rest, and check how many "
             "of the hidden products they **liked** (4–5★) appear in the top-K list.")
    eval_k = st.select_slider("K", options=[5, 10, 20], value=10)
    m = get_metrics(alpha, eval_k)
    metric_cols = [c for c in m.columns if c != "Model"]
    st.dataframe(m.style.format({c: "{:.3f}" for c in metric_cols})
                 .highlight_max(subset=metric_cols, color="#d4f4dd"),
                 hide_index=True, width="stretch")
    st.bar_chart(m.set_index("Model")[[f"NDCG@{eval_k}", f"Recall@{eval_k}"]], stack=False)
    st.caption("NDCG rewards putting liked items near the top. Coverage is the share of the "
               "catalogue that ever gets recommended. A popularity-only list shows the same "
               "few bestsellers to everyone.")

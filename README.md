# 🛍️ Smart Shop Recommender: AI Product Recommendation System for India

A hybrid product recommender for Indian e-commerce that combines **content-based filtering** (what a product *is*) with **collaborative filtering** (what *similar shoppers* liked). It ships with a Streamlit web app, a sample e-commerce dataset, offline evaluation and tests, so you can clone it and run it in under a minute.

### 🔴 [Try the live demo →](https://ai-item-recommender-2112.streamlit.app/)

No installation needed: open the link, pick a shopper, and adjust the sliders.

![App screenshot](docs/screenshot.png)

## ✨ Features

| Mode | What it does |
|---|---|
| 👤 **Recommend for a shopper** | Personalised top-K picks for an existing user, each with a plain-English reason ("Because you liked …") |
| ✨ **New visitor (cold start)** | Rate a few products and get instant recommendations; new users are folded into the model with no retraining |
| 🔗 **Similar products** | "Customers also considered", blending text similarity with co-rating patterns |
| 📊 **Model evaluation** | Live Precision@K, Recall@K, NDCG@K and catalog coverage for every model |
| 📦 **Browse catalog** | Search and filter the product catalog |

The **Customize** panel in the sidebar has controls for the collaborative ↔ content blend, the number of results, variety (MMR re-ranking), category, price band and minimum discount.

## 🇮🇳 Built for Indian shoppers

* **Prices in ₹ with Indian digit grouping**, e.g. ₹1,24,999 rather than ₹124,999, and price points that end in 9 (₹249, ₹1,299, ₹12,999)
* **M.R.P., selling price and "% off"** on every product, as on Flipkart, Amazon.in and Myntra
* **An Indian catalogue** of 280 products across 7 categories: kurtas, Banarasi sarees, Kolhapuri chappals, pressure cookers, mixer grinders, masala dabbas, ayurvedic skincare, basmati rice, desi ghee, UPSC/NEET/JEE prep books, cricket bats, carrom boards and more
* **Indian shoppers**: 600 sample shoppers with Indian names in 20 cities (Mumbai, Bengaluru, Kochi, Guwahati…)
* **Familiar shopping UI**: Bestseller badges, star ratings, "Customers who viewed this also viewed", price bands (Under ₹500 … ₹50,000+), discount filters (10%/30%/50% or more), and sorting by Popularity, Price: Low to High, Price: High to Low, Discount, or Customer rating

## 🧠 How it works

```
            ┌────────────────────┐        ┌──────────────────────────┐
products ──▶│ TF-IDF on name,    │        │ Truncated SVD on the     │◀── ratings
            │ category, brand,   │        │ user × product rating    │
            │ tags, description  │        │ matrix (latent factors)  │
            └─────────┬──────────┘        └────────────┬─────────────┘
                      │ content score                  │ collaborative score
                      └──────────────┬─────────────────┘
                                     ▼
          final = α · CF + (1 − α) · content + small popularity prior
                                     ▼
              filters (category, price) → MMR diversity → top-K + reasons
```

* **Content-based:** each product becomes a TF-IDF vector. A user's taste profile is the rating-weighted sum of the products they rated, and candidates are scored by cosine similarity to it.
* **Collaborative:** truncated SVD factorizes the user-item rating matrix into latent "taste" factors. New visitors are projected into the same space from their few ratings.
* **Hybrid:** both scores are min-max scaled and blended with weight α. Users with fewer than 10 ratings automatically lean more on content, which handles **cold start**. Users with no ratings get a Bayesian-average popularity ranking.
* **Diversity:** Maximal Marginal Relevance re-ranks results so the list isn't ten near-identical items.
* **Explainability:** every recommendation includes a reason, either the most similar product the user liked or the collaborative signal.

## 📊 Results

These are results on the bundled dataset: 20% of each user's ratings are held out, and we check how often the products they liked (4–5★) appear in the top 10. Reproduce them with `python scripts/evaluate.py`.

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage |
|---|---|---|---|---|
| Popularity baseline | 0.049 | 0.102 | 0.080 | 6% |
| Content-based | 0.145 | 0.328 | 0.263 | 100% |
| Collaborative (SVD) | 0.149 | 0.330 | 0.284 | 78% |
| **Hybrid (α = 0.5)** | **0.169** | **0.377** | **0.327** | 94% |

The hybrid beats either approach on its own and is about 4× better than recommending bestsellers.

![Catalogue](docs/catalogue.png)

## 🚀 Quick start

```bash
git clone https://github.com/bardhanarjun-rgb/ai-product-recommender.git
cd ai-product-recommender
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

Other commands:

```bash
pytest                              # run the test suite
python scripts/evaluate.py --k 10   # print evaluation metrics
python scripts/generate_data.py     # regenerate the sample dataset
```

## ☁️ Deploy a free live demo

1. Fork this repo (or use it directly if it is yours).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app**.
3. Pick this repo, branch `main` and main file `app.py`, then click **Deploy**.

You'll get a public URL like `https://<name>.streamlit.app` to share with reviewers.

## 🗂️ Use your own data

Replace the two CSVs in `data/`:

**`products.csv`** has the required columns `product_id, name, category, price, description`, with prices in ₹. The optional columns `mrp` and `discount_pct` enable M.R.P./"% off" display and the discount filter, and `brand, tags, price_tier` improve content matching.

**`users.csv`** (optional) has the columns `user_id, name, city` and is used for display names in the shopper picker.

**`ratings.csv`** has the required columns `user_id, product_id, rating` (1–5). If you only have purchases or clicks, use a constant such as `5`, or weight it by event type.

The loader validates columns and IDs on startup.

## 📁 Project structure

```
ai-product-recommender/
├── app.py                    # Streamlit web app
├── recommender/
│   ├── data.py               # Indian catalogue generator, ₹ formatting, loader
│   ├── models.py             # Popularity, Content, Collaborative, Hybrid models
│   └── evaluate.py           # train/test split + Precision/Recall/NDCG
├── scripts/
│   ├── generate_data.py
│   └── evaluate.py
├── tests/test_recommender.py
├── data/                     # products.csv, ratings.csv, users.csv (synthetic)
└── .github/workflows/ci.yml  # runs tests on every push
```

## 🛣️ Ideas for extension

* Swap TF-IDF for sentence embeddings (e.g. `sentence-transformers`) for semantic matching
* Use implicit-feedback models (ALS / BPR) for click and purchase logs
* Add a FastAPI endpoint for serving recommendations to other apps
* Add an LLM layer that writes natural-language explanations

## 📝 Notes

The bundled dataset is **synthetic**. It is generated with hidden user preferences so the models have a real signal to learn, but it isn't real customer data. Brand names and shoppers are fictional, and prices are realistic Indian market ranges in ₹.

## License

MIT, see [LICENSE](LICENSE).

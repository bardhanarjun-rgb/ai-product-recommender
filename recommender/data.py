"""Sample data generation and loading.

The bundled catalog is synthetic but structured like a real e-commerce
dataset: products with text attributes, and users whose ratings follow
hidden category/brand/price preferences, so the models have real signal
to learn from.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CATALOG = {
    "Electronics": {
        "brands": ["Voltix", "Sonara", "Nexon", "Pixelon", "Auralink"],
        "items": [
            ("Wireless Earbuds", "bluetooth audio noise-cancelling portable", (29, 199)),
            ("Over-Ear Headphones", "audio noise-cancelling studio comfort", (49, 349)),
            ("Smartwatch", "fitness tracker heart-rate gps wearable", (79, 399)),
            ("Bluetooth Speaker", "audio portable waterproof party", (25, 249)),
            ("4K Action Camera", "camera video waterproof travel adventure", (99, 449)),
            ("Mechanical Keyboard", "gaming typing rgb computer accessory", (39, 179)),
            ("Wireless Mouse", "computer accessory ergonomic office", (15, 99)),
            ("Power Bank 20000mAh", "charging portable travel battery", (19, 69)),
            ("Smart Home Hub", "smart-home voice assistant automation", (49, 149)),
            ("E-Reader", "reading books display travel", (89, 279)),
        ],
    },
    "Books": {
        "brands": ["Penfold Press", "Northwind Books", "Lumen House", "Quill & Co"],
        "items": [
            ("Machine Learning Handbook", "technology programming data-science ai learning", (25, 65)),
            ("Python Crash Course", "programming technology beginner learning", (20, 45)),
            ("Mystery Thriller Novel", "fiction mystery thriller suspense", (9, 25)),
            ("Science Fiction Saga", "fiction sci-fi space adventure", (10, 30)),
            ("Healthy Cooking Cookbook", "cooking recipes healthy kitchen food", (15, 40)),
            ("Personal Finance Guide", "finance money investing self-help", (12, 35)),
            ("Mindfulness Workbook", "self-help wellness meditation mindfulness", (10, 28)),
            ("Travel Photography Guide", "photography travel camera learning", (18, 45)),
            ("Startup Playbook", "business entrepreneurship startup leadership", (15, 40)),
            ("World History Atlas", "history non-fiction maps education", (20, 60)),
        ],
    },
    "Home & Kitchen": {
        "brands": ["CasaNova", "Hearthly", "KitchenPro", "Nestwell"],
        "items": [
            ("Espresso Machine", "coffee kitchen appliance barista", (99, 599)),
            ("Air Fryer", "cooking kitchen appliance healthy food", (49, 199)),
            ("Chef's Knife Set", "cooking kitchen knives steel", (39, 249)),
            ("Non-Stick Cookware Set", "cooking kitchen pans pots", (59, 299)),
            ("Robot Vacuum", "cleaning smart-home automation floor", (149, 599)),
            ("Scented Candle Set", "home decor relaxing fragrance", (15, 49)),
            ("Memory Foam Pillow", "bedroom sleep comfort", (25, 89)),
            ("Blender", "kitchen appliance smoothies healthy", (35, 179)),
            ("Indoor Plant Pot Set", "home decor plants garden", (19, 59)),
            ("Coffee Grinder", "coffee kitchen appliance barista", (25, 149)),
        ],
    },
    "Sports & Outdoors": {
        "brands": ["Trailbound", "PeakForm", "Stridex", "Aquaflex"],
        "items": [
            ("Yoga Mat", "fitness yoga exercise home-workout wellness", (19, 89)),
            ("Adjustable Dumbbells", "fitness strength home-workout gym", (79, 399)),
            ("Running Shoes", "running fitness footwear training", (59, 179)),
            ("Hiking Backpack", "hiking outdoor travel camping adventure", (49, 199)),
            ("Camping Tent", "camping outdoor hiking adventure", (79, 349)),
            ("Insulated Water Bottle", "hydration outdoor gym travel", (15, 45)),
            ("Resistance Bands", "fitness strength home-workout", (12, 39)),
            ("Cycling Helmet", "cycling safety outdoor", (35, 149)),
            ("Foam Roller", "fitness recovery yoga wellness", (15, 49)),
            ("Trekking Poles", "hiking outdoor trekking adventure", (29, 119)),
        ],
    },
    "Beauty & Personal Care": {
        "brands": ["Glowra", "PureLeaf", "Velvetine", "DermaCalm"],
        "items": [
            ("Vitamin C Serum", "skincare face brightening serum", (15, 69)),
            ("Hydrating Moisturizer", "skincare face hydration daily", (12, 59)),
            ("Sunscreen SPF 50", "skincare sun-protection daily outdoor", (10, 35)),
            ("Electric Toothbrush", "oral-care hygiene rechargeable", (29, 149)),
            ("Hair Dryer", "haircare styling appliance", (35, 249)),
            ("Beard Trimmer", "grooming men rechargeable", (25, 99)),
            ("Aromatherapy Diffuser", "wellness relaxing fragrance home", (19, 69)),
            ("Natural Shampoo", "haircare natural organic", (8, 29)),
            ("Face Cleanser", "skincare face cleansing daily", (8, 35)),
            ("Massage Gun", "wellness recovery fitness massage", (59, 299)),
        ],
    },
    "Fashion": {
        "brands": ["Urbanthread", "Northline", "Modiva", "Kestrel"],
        "items": [
            ("Leather Jacket", "outerwear leather style winter", (89, 399)),
            ("Denim Jeans", "casual denim everyday", (35, 129)),
            ("Running Jacket", "activewear running outdoor fitness", (45, 169)),
            ("Canvas Sneakers", "footwear casual everyday", (35, 119)),
            ("Wool Sweater", "knitwear winter cozy", (39, 149)),
            ("Travel Duffel Bag", "bags travel weekend", (39, 199)),
            ("Minimalist Wallet", "accessories leather slim", (19, 79)),
            ("Sunglasses", "accessories sun-protection style outdoor", (25, 199)),
            ("Silk Scarf", "accessories style elegant", (29, 129)),
            ("Smart Casual Shirt", "office shirt everyday style", (29, 99)),
        ],
    },
}

ADJECTIVES = ["Classic", "Pro", "Lite", "Max", "Eco", "Plus", "Elite", "Essential"]


def generate_products(seed: int = 42, variants_per_item: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    pid = 1
    for category, spec in CATALOG.items():
        for base_name, tags, (lo, hi) in spec["items"]:
            brands = rng.choice(spec["brands"], size=variants_per_item, replace=True)
            adjs = rng.choice(ADJECTIVES, size=variants_per_item, replace=False)
            for brand, adj in zip(brands, adjs):
                price = float(np.round(rng.uniform(lo, hi), 2))
                tier = "premium" if price > lo + 0.66 * (hi - lo) else (
                    "budget" if price < lo + 0.33 * (hi - lo) else "mid-range")
                name = f"{brand} {base_name} {adj}"
                description = (
                    f"{name}: a {tier} {base_name.lower()} from {brand}. "
                    f"Great for {', '.join(tags.split()[:3]).replace('-', ' ')}."
                )
                rows.append({
                    "product_id": pid,
                    "name": name,
                    "category": category,
                    "brand": brand,
                    "price": price,
                    "price_tier": tier,
                    "tags": tags,
                    "description": description,
                })
                pid += 1
    return pd.DataFrame(rows)


def generate_ratings(products: pd.DataFrame, n_users: int = 600, seed: int = 7) -> pd.DataFrame:
    """Simulate users with latent tastes (categories, tags, price sensitivity)."""
    rng = np.random.default_rng(seed)
    categories = sorted(products["category"].unique())
    all_tags = sorted({t for ts in products["tags"] for t in ts.split()})
    tag_index = {t: i for i, t in enumerate(all_tags)}

    # Product tag matrix
    tag_mat = np.zeros((len(products), len(all_tags)))
    for i, ts in enumerate(products["tags"]):
        for t in ts.split():
            tag_mat[i, tag_index[t]] = 1.0
    tag_mat /= np.linalg.norm(tag_mat, axis=1, keepdims=True)

    cat_idx = products["category"].map({c: i for i, c in enumerate(categories)}).to_numpy()
    price_z = (np.log(products["price"]) - np.log(products["price"]).mean()) / np.log(products["price"]).std()
    quality = rng.normal(0, 0.35, len(products))  # some products are just better
    brand_bias = products["brand"].map(
        {b: rng.normal(0, 0.25) for b in products["brand"].unique()}).to_numpy()

    rows = []
    for uid in range(1, n_users + 1):
        cat_pref = rng.dirichlet(np.full(len(categories), 0.35))
        tag_pref = rng.normal(0, 1, len(all_tags))
        price_sens = rng.normal(0, 0.5)
        affinity = (3.0 * cat_pref[cat_idx] * len(categories) / 6
                    + 0.6 * tag_mat @ tag_pref
                    - price_sens * price_z
                    + quality + brand_bias)
        n_ratings = int(rng.integers(8, 45))
        # users mostly interact with things they're drawn to
        p = np.exp(1.5 * affinity)
        p /= p.sum()
        chosen = rng.choice(len(products), size=n_ratings, replace=False, p=p)
        for j in chosen:
            score = 3.0 + 1.2 * affinity[j] + rng.normal(0, 0.6)
            rows.append({
                "user_id": uid,
                "product_id": int(products.iloc[j]["product_id"]),
                "rating": int(np.clip(np.round(score), 1, 5)),
            })
    return pd.DataFrame(rows)


def load_data(data_dir: Path | str = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load products.csv and ratings.csv; generate them if missing."""
    data_dir = Path(data_dir)
    products_path = data_dir / "products.csv"
    ratings_path = data_dir / "ratings.csv"
    if not products_path.exists() or not ratings_path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        products = generate_products()
        ratings = generate_ratings(products)
        products.to_csv(products_path, index=False)
        ratings.to_csv(ratings_path, index=False)
    products = pd.read_csv(products_path)
    ratings = pd.read_csv(ratings_path)
    validate(products, ratings)
    return products, ratings


def validate(products: pd.DataFrame, ratings: pd.DataFrame) -> None:
    required_p = {"product_id", "name", "category", "price", "description"}
    required_r = {"user_id", "product_id", "rating"}
    missing_p = required_p - set(products.columns)
    missing_r = required_r - set(ratings.columns)
    if missing_p:
        raise ValueError(f"products.csv missing columns: {sorted(missing_p)}")
    if missing_r:
        raise ValueError(f"ratings.csv missing columns: {sorted(missing_r)}")
    unknown = set(ratings["product_id"]) - set(products["product_id"])
    if unknown:
        raise ValueError(f"ratings reference {len(unknown)} unknown product_ids")

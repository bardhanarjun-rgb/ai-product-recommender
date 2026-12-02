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

# Brand names are fictional. Prices are realistic Indian selling prices in INR.
CATALOG = {
    "Mobiles & Electronics": {
        "brands": ["Zenvo", "Sonix", "Voltara", "Nimbus", "Tarang Audio"],
        "items": [
            ("Wireless Earbuds", "audio bluetooth gaming-mode travel music", (999, 4999)),
            ("Bluetooth Neckband", "audio bluetooth fast-charging music commute", (799, 2499)),
            ("Smartwatch", "fitness wearable heart-rate bluetooth-calling", (1499, 7999)),
            ("Bluetooth Speaker", "audio party portable music bass", (999, 5999)),
            ("Power Bank 20000mAh", "charging travel fast-charging portable", (999, 2499)),
            ("5G Smartphone 8GB RAM", "smartphone 5g camera gaming", (12999, 29999)),
            ("Smart TV 43 inch 4K", "television entertainment streaming home", (19999, 39999)),
            ("Wi-Fi Router Dual Band", "internet work-from-home networking", (1299, 4999)),
            ("Keyboard Mouse Combo", "computer work-from-home office", (699, 2499)),
            ("Fast Charger 65W", "charging smartphone fast-charging", (699, 1999)),
        ],
    },
    "Fashion": {
        "brands": ["Rangrez", "Tantu", "UrbanDesi", "Chhaya", "Kalakari"],
        "items": [
            ("Cotton Kurta", "ethnic-wear cotton daily-wear festive", (499, 1999)),
            ("Banarasi Silk Saree", "ethnic-wear silk wedding festive traditional", (1999, 9999)),
            ("Kurta Pyjama Set", "ethnic-wear men festive wedding", (999, 3499)),
            ("Anarkali Suit Set", "ethnic-wear women festive wedding", (1299, 4999)),
            ("Nehru Jacket", "ethnic-wear men festive wedding", (1199, 3499)),
            ("Slim Fit Jeans", "western-wear casual denim daily-wear", (799, 2499)),
            ("Running Sports Shoes", "footwear sports running fitness", (999, 3999)),
            ("Kolhapuri Chappals", "footwear ethnic-wear handcrafted traditional", (499, 1499)),
            ("Oxidised Jhumka Earrings", "jewellery ethnic-wear festive handcrafted", (199, 799)),
            ("Laptop Backpack", "bags office college travel", (699, 2499)),
        ],
    },
    "Home & Kitchen": {
        "brands": ["Rasoi Pro", "GharSe", "Pakwan", "Aangan", "Sujata Home"],
        "items": [
            ("Pressure Cooker 5L", "cookware indian-cooking kitchen daily-use", (1299, 3499)),
            ("Mixer Grinder 750W", "appliance indian-cooking kitchen chutney masala", (2499, 6999)),
            ("Non-Stick Tawa", "cookware indian-cooking roti dosa kitchen", (499, 1499)),
            ("Stainless Steel Dinner Set", "dining steel kitchen family", (1499, 4999)),
            ("RO Water Purifier", "appliance health water home", (6999, 18999)),
            ("BLDC Ceiling Fan", "appliance energy-saving summer home", (2499, 5999)),
            ("Induction Cooktop", "appliance indian-cooking kitchen energy-saving", (1799, 3999)),
            ("Jaipuri Cotton Bedsheet", "home-decor cotton handcrafted traditional bedroom", (499, 1499)),
            ("Electric Kettle", "appliance kitchen tea travel", (599, 1799)),
            ("Wooden Masala Dabba", "kitchen indian-cooking masala storage", (299, 999)),
        ],
    },
    "Beauty & Personal Care": {
        "brands": ["Vedaroop", "Kesar Glow", "Ayurroop", "Neelam Naturals", "Saumya"],
        "items": [
            ("Neem Tulsi Face Wash", "skincare ayurvedic herbal daily-use", (149, 399)),
            ("Kumkumadi Face Oil", "skincare ayurvedic glow saffron", (399, 1499)),
            ("Smudge-Proof Kajal", "makeup eyes daily-use", (99, 299)),
            ("Bhringraj Hair Oil", "haircare ayurvedic herbal hair-fall", (199, 599)),
            ("Sunscreen SPF 50 PA++++", "skincare sun-protection summer daily-use", (299, 799)),
            ("Beard Trimmer", "grooming men rechargeable", (899, 2499)),
            ("Hair Dryer 1200W", "haircare styling appliance", (799, 2499)),
            ("Herbal Shampoo", "haircare herbal ayurvedic daily-use", (199, 549)),
            ("Matte Lipstick", "makeup lips festive", (199, 899)),
            ("Haldi Chandan Ubtan", "skincare ayurvedic herbal glow traditional", (199, 599)),
        ],
    },
    "Grocery & Gourmet": {
        "brands": ["Khet Fresh", "Desi Pantry", "Swaadshala", "Annadata Organics"],
        "items": [
            ("Basmati Rice 5kg", "staples rice indian-cooking daily-use", (549, 1299)),
            ("A2 Desi Cow Ghee 1L", "staples ghee healthy traditional", (799, 1799)),
            ("Garam Masala 100g", "masala spices indian-cooking", (79, 249)),
            ("Assam CTC Tea 1kg", "tea beverages chai daily-use", (399, 899)),
            ("Cold-Pressed Mustard Oil 1L", "staples cooking-oil healthy indian-cooking", (199, 399)),
            ("Premium Dry Fruits Mix 500g", "dry-fruits healthy snacks festive gifting", (499, 1299)),
            ("Organic Jaggery Powder", "sweetener organic healthy traditional", (99, 299)),
            ("Ragi Millet Flour 1kg", "millets healthy organic atta", (99, 249)),
            ("Darjeeling Green Tea", "tea beverages healthy wellness", (299, 799)),
            ("Homestyle Mango Pickle", "pickle achaar traditional indian-cooking", (149, 399)),
        ],
    },
    "Books": {
        "brands": ["Gyan Prakashan", "Akshar Books", "Pustak Ghar", "Vidya Publications"],
        "items": [
            ("UPSC Prelims Complete Guide", "exam-prep upsc civil-services study", (399, 999)),
            ("NEET Biology Question Bank", "exam-prep neet medical study", (499, 1199)),
            ("JEE Main Physics Practice Book", "exam-prep jee engineering study", (499, 1299)),
            ("Hindi Novel Collection", "fiction hindi literature", (149, 399)),
            ("Mahabharata Retold", "mythology fiction indian-culture", (199, 499)),
            ("Personal Finance for Indians", "finance investing mutual-funds self-help", (249, 599)),
            ("Modern Indian History", "history non-fiction exam-prep indian-culture", (299, 799)),
            ("Bhagavad Gita with Commentary", "spirituality philosophy indian-culture", (199, 699)),
            ("Startup India Playbook", "business startup entrepreneurship self-help", (299, 699)),
            ("Panchatantra Stories for Kids", "children stories indian-culture", (149, 399)),
        ],
    },
    "Sports & Fitness": {
        "brands": ["Shikhar Sports", "Dhyan Fitness", "Pitch King", "Khiladi"],
        "items": [
            ("English Willow Cricket Bat", "cricket sports professional", (2999, 12999)),
            ("Kashmir Willow Cricket Bat", "cricket sports beginner", (999, 2999)),
            ("Cricket Kit Bag", "cricket sports bags", (899, 2999)),
            ("Yoga Mat 6mm", "yoga fitness home-workout wellness", (399, 1499)),
            ("Badminton Racquet", "badminton sports outdoor", (699, 3499)),
            ("Football Size 5", "football sports outdoor", (399, 1499)),
            ("PVC Dumbbell Set", "fitness strength home-workout gym", (999, 3999)),
            ("21-Speed Geared Cycle", "cycling fitness outdoor commute", (8999, 19999)),
            ("Carrom Board Full Size", "indoor-games family traditional", (999, 3499)),
            ("Skipping Rope", "fitness cardio home-workout", (149, 499)),
        ],
    },
}

ADJECTIVES = ["Classic", "Pro", "Lite", "Max", "Eco", "Plus", "Elite", "Essential"]

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Arjun", "Rohan", "Karthik", "Siddharth", "Rahul", "Vikram",
    "Ishaan", "Manish", "Suresh", "Anil", "Harpreet", "Imran", "Joseph", "Sanjay", "Nikhil",
    "Priya", "Ananya", "Diya", "Kavya", "Meera", "Sneha", "Pooja", "Lakshmi", "Neha", "Aisha",
    "Riya", "Shreya", "Divya", "Fatima", "Simran", "Anjali", "Deepa", "Gayatri", "Nandini", "Tanvi",
]
CITIES = [
    "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad",
    "Jaipur", "Lucknow", "Kochi", "Chandigarh", "Indore", "Bhubaneswar", "Guwahati", "Nagpur",
    "Coimbatore", "Patna", "Surat", "Visakhapatnam",
]


def india_price(x: float) -> int:
    """Round to the 'ends in 9' price points Indian stores use: ₹249, ₹1,299, ₹12,999."""
    if x < 1000:
        step = 10 if x < 300 else 50
        return int(max(step, round(x / step) * step) - 1)
    return int(max(100, round(x / 100) * 100) - 1) if x < 10000 else int(round(x / 1000) * 1000 - 1)


def format_inr(amount: float, symbol: bool = True) -> str:
    """Indian digit grouping: 1234567 -> ₹12,34,567."""
    n = int(round(amount))
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups) + "," + tail
    return f"{sign}{'₹' if symbol else ''}{s}"


def generate_products(seed: int = 42, variants_per_item: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    pid = 1
    for category, spec in CATALOG.items():
        for base_name, tags, (lo, hi) in spec["items"]:
            brands = rng.choice(spec["brands"], size=variants_per_item, replace=True)
            adjs = rng.choice(ADJECTIVES, size=variants_per_item, replace=False)
            for brand, adj in zip(brands, adjs):
                price = india_price(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                discount = int(rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
                                          p=[.04, .04, .1, .1, .12, .1, .1, .08, .08, .06, .06, .04, .04, .02, .02]))
                mrp = india_price(price / (1 - discount / 100)) if discount else price
                mrp = max(mrp, price)
                discount = int(round(100 * (1 - price / mrp)))
                if discount < 5:  # Indian stores don't advertise 1-4% off
                    mrp, discount = price, 0
                tier = "premium" if price > lo + 0.66 * (hi - lo) else (
                    "budget" if price < lo + 0.33 * (hi - lo) else "mid-range")
                name = f"{brand} {base_name} {adj}"
                readable = ", ".join(t.replace("-", " ") for t in tags.split()[:3])
                description = (f"{tier.capitalize()} {base_name.lower()} from {brand}. "
                               f"Ideal for {readable}.")
                rows.append({
                    "product_id": pid,
                    "name": name,
                    "category": category,
                    "brand": brand,
                    "price": price,
                    "mrp": mrp,
                    "discount_pct": discount,
                    "price_tier": tier,
                    "tags": tags,
                    "description": description,
                })
                pid += 1
    return pd.DataFrame(rows)


def generate_users(n_users: int = 600, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "user_id": np.arange(1, n_users + 1),
        "name": rng.choice(FIRST_NAMES, n_users),
        "city": rng.choice(CITIES, n_users),
    })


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
        generate_users(ratings["user_id"].max()).to_csv(data_dir / "users.csv", index=False)
    products = pd.read_csv(products_path)
    ratings = pd.read_csv(ratings_path)
    validate(products, ratings)
    return products, ratings


def load_users(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Optional shopper display names/cities (users.csv). Falls back to IDs."""
    path = Path(data_dir) / "users.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["user_id", "name", "city"])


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

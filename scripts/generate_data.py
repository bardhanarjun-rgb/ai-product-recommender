"""Regenerate the bundled sample dataset in data/.

Usage:  python scripts/generate_data.py [--users 600] [--seed 42]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recommender.data import DATA_DIR, generate_products, generate_ratings, generate_users  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    products = generate_products(seed=args.seed)
    ratings = generate_ratings(products, n_users=args.users, seed=args.seed + 1)
    DATA_DIR.mkdir(exist_ok=True)
    products.to_csv(DATA_DIR / "products.csv", index=False)
    ratings.to_csv(DATA_DIR / "ratings.csv", index=False)
    generate_users(args.users).to_csv(DATA_DIR / "users.csv", index=False)
    print(f"Wrote {len(products)} products and {len(ratings)} ratings "
          f"from {ratings.user_id.nunique()} users to {DATA_DIR}")


if __name__ == "__main__":
    main()

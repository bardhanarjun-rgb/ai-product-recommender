"""Print offline evaluation metrics for all models.

Usage:  python scripts/evaluate.py [--k 10] [--alpha 0.5]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recommender import load_data  # noqa: E402
from recommender.evaluate import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()
    products, ratings = load_data()
    print(evaluate(products, ratings, k=args.k, alpha=args.alpha).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

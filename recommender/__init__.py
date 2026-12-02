"""AI Product Recommender: hybrid content-based + collaborative filtering."""
from .data import format_inr, generate_products, generate_ratings, generate_users, load_data, load_users
from .models import (
    CollaborativeRecommender,
    ContentRecommender,
    HybridRecommender,
    PopularityRecommender,
    Recommendation,
)

__all__ = [
    "load_data", "load_users", "format_inr", "generate_products", "generate_ratings",
    "generate_users",
    "HybridRecommender", "ContentRecommender", "CollaborativeRecommender",
    "PopularityRecommender", "Recommendation",
]
__version__ = "1.1.0"

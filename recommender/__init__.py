"""AI Product Recommender: hybrid content-based + collaborative filtering."""
from .data import generate_products, generate_ratings, load_data
from .models import (
    CollaborativeRecommender,
    ContentRecommender,
    HybridRecommender,
    PopularityRecommender,
    Recommendation,
)

__all__ = [
    "load_data", "generate_products", "generate_ratings",
    "HybridRecommender", "ContentRecommender", "CollaborativeRecommender",
    "PopularityRecommender", "Recommendation",
]
__version__ = "1.0.0"

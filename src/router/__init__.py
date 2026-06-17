"""src/router/__init__.py — public surface for the router sub-package."""
from src.router.base import RoutingPolicy
from src.router.cascade import CascadeRouter

__all__ = ["RoutingPolicy", "CascadeRouter"]

"""Geometric deep learning for mechanism design.

Does building action-relabeling symmetry into a network help it learn better
subsidy mechanisms for normal-form games -- more efficiently, and with better
generalization outside the training distribution?
"""

from . import baselines, behavior, evaluate, games, mechanism, models, train

__all__ = ["baselines", "behavior", "evaluate", "games", "mechanism", "models", "train"]
__version__ = "0.1.0"

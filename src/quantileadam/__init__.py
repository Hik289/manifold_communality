"""QuantileAdam: Adam for groups of ordered thresholds (spline knots, cutpoints, bin edges) in
quantile coordinates."""
from .quantile import QuantileChart
from .optim import KnotOptimizer, QuantileAdam, Thresholds

__all__ = ['QuantileChart', 'KnotOptimizer', 'QuantileAdam', 'Thresholds']
__version__ = '1.0.0'

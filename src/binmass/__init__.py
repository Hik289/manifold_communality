"""BinMass: optimization of groups of ordered thresholds (spline knots, cutpoints, bin edges) in mass
coordinates, the centred log-masses of the histogram they induce on the data."""
from .quantile import QuantileChart
from .optim import BinMass, KnotOptimizer, Thresholds

__all__ = ['BinMass', 'QuantileChart', 'KnotOptimizer', 'Thresholds']
__version__ = '1.0.0'

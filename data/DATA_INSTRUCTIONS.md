# Data

`python experiments/prepare_data.py` downloads the regression data sets from OpenML with scikit-learn and stores
them as `.npz` files under `data/tabular/` (or under `$QUANTILEADAM_DATA` if it is set). Only numerical features are
kept and rows with missing values are dropped. The ordinal tasks cut the regression target into classes of equal
training frequency when they are loaded.

| Data set | OpenML id | Used for |
| :-- | :-- | :-- |
| California housing | scikit-learn loader | ordinal regression |
| House-16H | 574 | ordinal regression |
| Kin8nm | 189 | ordinal regression, class-count sweep |
| Sulfur | 23515 | ordinal regression |
| Superconduct | 43174 | ordinal regression |
| Miami housing 2016 | 43093 | ordinal regression |
| Wine quality | 287 | ordinal regression (7 grades) |

The Feynman equations, the special functions and the synthetic functions of the KAN experiments are generated on
the fly by `src/quantileadam/feynman.py`, `special.py` and `data.py`; they need no download.

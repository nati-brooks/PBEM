[![DOI](https://zenodo.org/badge/github/1486807067.svg)](https://doi.org/10.5281/zenodo.24923447)

# PBEM: Probability-Based Equilibrium Model

Reference implementation of the model in Brooks N, Tagar Z, *A probability-based equilibrium model of spatial accessibility to healthcare: application to emergency departments in Israel* (International Journal of Health Geographics, submitted).

PBEM allocates each locality's population across all facilities with a Huff-type probability. A facility's attractiveness depends on its own supply-demand ratio, and that ratio depends on the allocation. The model is therefore solved as a damped fixed-point iteration. It returns, for each locality, a supply-demand ratio (SDR) and a travel cost (TC), and, for each facility, its allocated demand.

PBEM is not specific to emergency departments: any facilities with fixed capacity, a population and a travel-cost matrix can be used." People outside health often find methods through code rather than journals.

## Requirements

Python 3.9 or later, and numpy. The demo also needs pandas and matplotlib.

## Usage

```python
import numpy as np
from pbem import run_pbem

# D: population of each locality (n,)
# S: capacity of each facility (m,), e.g. emergency department beds
# C: travel cost from each locality to each facility (n, m), e.g. road km
r = run_pbem(D, S, C, h=0.2, w_max=0.99, L=4, eps=1.0)

r.SDR * 10_000      # beds per 10,000 residents, per locality
r.TC                # travel cost (TC), per locality
r.Q                 # demand allocated to each facility
r.relative_load(S)  # load per unit of capacity relative to the overall average
r.P                 # locality-by-facility probability matrix
r.iterations, r.alpha, r.lam
```

Running `python pbem.py` solves a small synthetic example.

## Demo

`pbem_demo.py` builds a synthetic region (300 localities, 5 facilities; `synthetic_data.py`), runs PBEM and draws seven figures: the region, locality SDR and TC, facility-use probabilities, locality-specific distance decay, convergence, the effect of the availability exponent, and a capacity scenario. It needs pandas and matplotlib as well as numpy, and writes the figures and the synthetic data to `figures/`. It runs as a script or cell by cell in Jupyter or VS Code.

## Parameters

|Parameter|Meaning|Paper|
|-|-|-|
|`h`|Travel horizon: share of overall capacity within each locality's distance-decay slope|Methods; Appendix B|
|`w_max`|Distance-decay weight of the nearest facility; the horizon facility receives `1 - w_max`|Methods; Appendix B|
|`L`|Relative load tolerance; sets the availability exponent `alpha = ln(w_max / (1 - w_max)) / ln(L)`|Methods; Appendix C|
|`eps`|Convergence tolerance: stop when no facility's demand changes by more than `eps` persons|Appendix D.2|

The damping parameter is derived from alpha as `lambda = 2 / (2 + alpha)` (Appendix D.4). Travel costs below `min_cost` (default 0.5) are set to `min_cost` (Appendix B.4).

## Data

The Israeli data used in the paper are not distributed with the code. See the paper's Availability of data and materials statement.

## License

MIT. See LICENSE.

## Citation

Brooks N, Tagar Z. PBEM: Probability-Based Equilibrium Model [computer program]. Version 1.0.0. Zenodo; 2026. doi:doi:[10.5281/zenodo.24923448](https://doi.org/10.5281/zenodo.24923448)

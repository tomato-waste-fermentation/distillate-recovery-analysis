# Distillate recovery analysis

Data and Python scripts for a response-surface and random-forest analysis of distillate recovery from fermented tomato juice.

## Contents

| File | Description |
| --- | --- |
| `runs.csv` | All 13 experimental runs. Repeated settings are retained. |
| `validation.py` | Leave-one-operating-condition-out comparison of four models, with errors split by training-hull support. |
| `design.py` | Hull-constrained operating candidates and criteria for selecting additional experimental settings. |
| `requirements.txt` | Python dependencies. scikit-learn is pinned to 1.8.0. |
| `LICENSE` | MIT License (code). |
| `LICENSE-DATA` | Creative Commons Attribution 4.0 International (data). |

## Data

Each row of `runs.csv` records:

| Column | Meaning |
| --- | --- |
| `run` | Run label. Labels identify records, not execution order. |
| `yeast_g` | Yeast mass (g) |
| `duration_h` | Fermentation duration (h) |
| `recovery_pct` | Collected distillate volume as a percentage of the nominal 200 mL juice volume |
| `position` | Design position: Factorial, Axial or Center |

The design is a two-factor central composite layout with coding a = (yeast_g − 15)/5 and b = (duration_h − 64)/8. It has four factorial points, four axial points at distance 2, and five repetitions at the center (15 g, 64 h).

`recovery_pct` is a distillate-volume recovery. No ethanol assay accompanies it, so it is not an ethanol yield.

## Running the analysis

From this directory, run the following commands with Python 3.11 or later.

```sh
python -m pip install -r requirements.txt
python validation.py
python design.py
```

The validation script holds out each distinct experimental setting and compares four models: training mean, linear regression, quadratic regression and a random forest. The design script finds the hull-constrained quadratic maximum and the candidate that maximizes the 95% simultaneous lower mean bound. It also compares a region-average criterion with a criterion targeted to the contrast between the two leading settings. Both scripts print numerical results and save plots in `figures/`.

### Expected output

With scikit-learn 1.8.0, `validation.py` reports pooled held-out RMSE of 1.380 (mean), 0.414 (linear), 0.475 (quadratic) and 0.978 (random forest) percentage points.

`design.py` reports:

- the unpenalized hull maximum near 15.26 g / 79.59 h (fitted recovery 6.193%)
- the lower-bound candidate near 16.95 g / 76.25 h (lower bound 5.110%)
- a 17.79% reduction in average fitted-mean variance from three greedy additional runs
- a 23.54% reduction in contrast variance from one targeted run at 13.375 g / 77.4 h

Random-forest results can differ slightly under other scikit-learn versions.

## License

- Code (`*.py`): MIT License. See [`LICENSE`](LICENSE).
- Data (`runs.csv`): Creative Commons Attribution 4.0 International (CC BY 4.0). See [`LICENSE-DATA`](LICENSE-DATA).

If you use the data or code, please cite the accompanying article.

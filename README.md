# Hourly Bike Rental Demand

Estimates future hourly rentals from calendar and weather inputs using a chronological holdout.

[Run the project](#quick-start) · [Verification](#verification) · [Files](#repository-map)

| | |
| --- | --- |
| Stack | Python · pandas · Gradient boosting |
| Entry point | [`baseline.py`](baseline.py) |
| Focus | demand-forecasting · gradient-boosting · time-series · bike-sharing |

## How it works

`Weather and calendar → time-based holdout → hourly baseline and boosted regressor → error metrics`

## Quick start

```sh
python -m pip install -r requirements.txt
python baseline.py
```

The model excludes `casual` and `registered`, which add up to the target and are unavailable before an hour starts. MAE measures error in rentals, and RMSLE measures relative error on the nonnegative counts.

The [original notebook](Bike%20Sharing%20Demand.ipynb) includes exploratory charts and a linear regression exercise. The unlabeled [competition test file](test.csv) is available for prediction.

## Verification

In the bundled holdout, the boosted model reduced MAE from 118.0 to 89.9 rentals and RMSLE from 0.711 to 0.541.

## Repository map

| Path | Purpose |
| --- | --- |
| [`baseline.py`](baseline.py) | Chronological evaluation |
| [`Bike Sharing Demand.ipynb`](Bike%20Sharing%20Demand.ipynb) | Exploration notebook |
| [`train.csv`](train.csv) | Labeled sample |
| [`test.csv`](test.csv) | Unlabeled competition file |

## Scope

The competition test data has no labels. The benchmark uses a held-out portion of the supplied training series.

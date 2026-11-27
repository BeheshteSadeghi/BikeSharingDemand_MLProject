# Hourly Bike Sharing Demand

Forecast hourly rentals using calendar and weather features. The reproducible experiment holds out the latest 20% of the labeled observations and compares a tree model to a simple hourly baseline.

```sh
python -m pip install -r requirements.txt
python baseline.py
```

The model excludes `casual` and `registered`, which add up to the target and are unavailable before an hour starts. MAE measures error in rentals, and RMSLE measures relative error on the nonnegative counts.

The [original notebook](Bike%20Sharing%20Demand.ipynb) includes exploratory charts and a linear regression exercise. The unlabeled [competition test file](test.csv) is available for prediction.

## Example result

On the August–December 2012 holdout in the bundled data, gradient boosting reduced MAE from **118.0 to 89.9 rentals** and RMSLE from **0.711 to 0.541**.

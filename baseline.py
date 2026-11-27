from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_log_error

frame = pd.read_csv(Path(__file__).with_name('train.csv'), parse_dates=['datetime']).sort_values('datetime')
frame['hour'] = frame['datetime'].dt.hour
frame['weekday'] = frame['datetime'].dt.dayofweek
frame['month'] = frame['datetime'].dt.month
features = frame.drop(columns=['datetime', 'casual', 'registered', 'count'])
target = frame['count']
split = int(.8 * len(frame))
train_x, test_x = features.iloc[:split], features.iloc[split:]
train_y, test_y = target.iloc[:split], target.iloc[split:]
hourly = train_y.groupby(train_x['hour']).median()
model = HistGradientBoostingRegressor(max_iter=250, random_state=42)
model.fit(train_x, train_y)
predictions = {
    'historical hourly median': test_x['hour'].map(hourly).fillna(train_y.median()),
    'gradient boosting': model.predict(test_x).clip(min=0),
}
print(f'Test period {frame.datetime.iloc[split].date()}–{frame.datetime.iloc[-1].date()}')
for name, predicted in predictions.items():
    print(f'{name:26} MAE {mean_absolute_error(test_y, predicted):.2f} | RMSLE {mean_squared_log_error(test_y, predicted)**.5:.3f}')

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error

input_file = 'traffic_data.txt'
data = []

try:
    with open(input_file, 'r') as f:
        for line in f.readlines():
            items = line[:-1].split(',')
            data.append(items)
    data = np.array(data)
except FileNotFoundError:
    print(f"Помилка: Файл {input_file} не знайдено.")
    exit()

label_encoder = []
X_encoded = np.empty(data.shape)

for i in range(data.shape[1]):
    if data[0, i].isdigit() or (data[0, i].startswith('-') and data[0, i][1:].isdigit()):
        X_encoded[:, i] = data[:, i]
    else:
        le = preprocessing.LabelEncoder()
        X_encoded[:, i] = le.fit_transform(data[:, i])
        label_encoder.append(le)

X = X_encoded[:, :-1].astype(int)
y = X_encoded[:, -1].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)

params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}
regressor = ExtraTreesRegressor(**params)
regressor.fit(X_train, y_train)

y_test_pred = regressor.predict(X_test)
mae = mean_absolute_error(y_test, y_test_pred)
print(f"Середня абсолютна помилка (MAE) = {round(mae, 2)}")

test_datapoint = ['Saturday', '10:20', 'Atlanta', 'no']
test_datapoint_encoded = np.zeros(len(test_datapoint))
count = 0

for i, item in enumerate(test_datapoint):
    if item.isdigit():
        test_datapoint_encoded[i] = int(item)
    else:
        test_datapoint_encoded[i] = label_encoder[count].transform([item])[0]
        count += 1

predicted_traffic = regressor.predict([test_datapoint_encoded])[0]
print(f"Прогнозована інтенсивність руху для {test_datapoint}: {round(predicted_traffic, 2)}")
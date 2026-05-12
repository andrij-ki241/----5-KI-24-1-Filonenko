import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_squared_error, explained_variance_score
from sklearn.model_selection import train_test_split

X = np.random.rand(500, 13)
y = 20 + 5 * X[:, 5] - 3 * X[:, 12] + np.random.randn(500)

feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

regressor = AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=400, random_state=7)
regressor.fit(X_train, y_train)

y_pred = regressor.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
evs = explained_variance_score(y_test, y_pred)

print(f"Середньоквадратична помилка (MSE) = {round(mse, 2)}")
print(f"Показник поясненої дисперсії (EVS) = {round(evs, 2)}")

feature_importances = regressor.feature_importances_
feature_importances = 100.0 * (feature_importances / max(feature_importances))
index_sorted = np.flipud(np.argsort(feature_importances))

pos = np.arange(index_sorted.shape[0]) + 0.5

plt.figure(figsize=(12, 7))
plt.bar(pos, feature_importances[index_sorted], align='center', color='royalblue', edgecolor='black')
plt.xticks(pos, [feature_names[i] for i in index_sorted])
plt.ylabel('Відносна важливість (%)')
plt.title('Важливість ознак за допомогою регресора AdaBoost')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()
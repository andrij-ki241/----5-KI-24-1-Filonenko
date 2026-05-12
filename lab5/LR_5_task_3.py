import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report
import warnings

warnings.filterwarnings("ignore")

input_file = 'data_random_forests.txt'

try:
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1]
except FileNotFoundError:
    print(f"Помилка: Файл {input_file} не знайдено.")
    exit()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)

parameter_grid = [
    {'n_estimators': [100], 'max_depth': [2, 4, 7, 12, 16]}, 
    {'max_depth': [4], 'n_estimators': [25, 50, 100, 250]}
]

metrics = ['precision_weighted', 'recall_weighted']

for metric in metrics:
    print(f"\n##### Пошук оптимальних параметрів для метрики: {metric}")
    
    classifier = GridSearchCV(
        ExtraTreesClassifier(random_state=0), 
        parameter_grid, 
        cv=5, 
        scoring=metric
    )
    classifier.fit(X_train, y_train)

    print("\nОцінки сітки параметрів:")
    results = classifier.cv_results_
    for mean_score, params in zip(results['mean_test_score'], results['params']):
        print(f"{params} --> {round(mean_score, 3)}")

    print(f"\nНайкращі параметри: {classifier.best_params_}")

    y_pred = classifier.predict(X_test)
    print("\nЗвіт про продуктивність моделі:\n")
    print(classification_report(y_test, y_pred))
    print("#" * 40)
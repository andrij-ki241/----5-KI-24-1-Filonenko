import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

def visualize_classifier(classifier, X, y, title=''):
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    mesh_step_size = 0.01
    x_values, y_values = np.meshgrid(np.arange(x_min, x_max, mesh_step_size), 
                                     np.arange(y_min, y_max, mesh_step_size))
    output = classifier.predict(np.c_[x_values.ravel(), y_values.ravel()])
    output = output.reshape(x_values.shape)
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(x_values, y_values, output, cmap=plt.cm.Paired, shading='auto')
    plt.scatter(X[:, 0], X[:, 1], c=y, s=75, edgecolors='black', linewidth=1, cmap=plt.cm.Paired)
    plt.title(title)
    plt.xlabel('Ознака 1')
    plt.ylabel('Ознака 2')
    plt.show()

classifier_type = 'rf' 
input_file = 'data_random_forests.txt'

try:
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1]
except FileNotFoundError:
    print(f"Помилка: Файл {input_file} не знайдено.")
    exit()

plt.figure(figsize=(10, 6))
markers = ['s', 'o', '^']
for i, marker in enumerate(markers):
    class_data = X[y == i]
    plt.scatter(class_data[:, 0], class_data[:, 1], s=75, facecolors='white', 
                edgecolors='black', marker=marker, label=f'Клас-{i}')
plt.title('Вхідні дані')
plt.legend()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)
params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}

if classifier_type == 'rf':
    classifier = RandomForestClassifier(**params)
    title_suffix = '(Випадковий ліс)'
else:
    classifier = ExtraTreesClassifier(**params)
    title_suffix = '(Гранично випадковий ліс)'

classifier.fit(X_train, y_train)
visualize_classifier(classifier, X_train, y_train, 'Навчальний набір ' + title_suffix)

y_test_pred = classifier.predict(X_test)
visualize_classifier(classifier, X_test, y_test, 'Тестовий набір ' + title_suffix)

class_names = ['Клас-0', 'Клас-1', 'Клас-2']
print("\n" + "#"*40)
print(f"Ефективність класифікатора ({classifier_type.upper()}) на тестових даних\n")
print(classification_report(y_test, y_test_pred, target_names=class_names))
print("#"*40 + "\n")

test_datapoints = np.array([[5, 5], [3, 6], [6, 4], [7, 2], [4, 4], [5, 2]])
print("Міра впевненості:")
for datapoint in test_datapoints:
    probabilities = classifier.predict_proba([datapoint])[0]
    predicted_class = 'Клас-' + str(np.argmax(probabilities))
    print(f'Точка: {datapoint} | Передбачено: {predicted_class} | Ймовірності: {probabilities}')

visualize_classifier(classifier, test_datapoints, [0]*len(test_datapoints), 'Тестові точки даних ' + title_suffix)
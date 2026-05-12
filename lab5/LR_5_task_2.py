import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings

warnings.filterwarnings("ignore")

def visualize_classifier(classifier, X, y, title=''):
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    mesh_step_size = 0.01
    x_values, y_values = np.meshgrid(np.arange(x_min, x_max, mesh_step_size), 
                                     np.arange(y_min, y_max, mesh_step_size))
    
    output = classifier.predict(np.c_[x_values.ravel(), y_values.ravel()])
    output = output.reshape(x_values.shape)
    
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(x_values, y_values, output, cmap=plt.cm.Paired, shading='auto', alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=75, edgecolors='black', linewidth=1, cmap=plt.cm.Paired)
    plt.title(title)
    plt.show()

input_file = 'data_imbalance.txt'
try:
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1]
except FileNotFoundError:
    print(f"Помилка: Файл {input_file} не знайдено.")
    exit()

class_0 = np.array(X[y==0])
class_1 = np.array(X[y==1])

plt.figure(figsize=(10, 6))
plt.scatter(class_0[:, 0], class_0[:, 1], s=75, color='black', marker='x', label='Клас-0 (Меншість)')
plt.scatter(class_1[:, 0], class_1[:, 1], s=75, facecolors='none', edgecolors='black', marker='o', label='Клас-1 (Більшість)')
plt.title('Вхідні дані з дисбалансом класів')
plt.legend()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)

params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0, 'class_weight': 'balanced'}
classifier = ExtraTreesClassifier(**params)
classifier.fit(X_train, y_train)

visualize_classifier(classifier, X_train, y_train, 'Навчальний набір даних (Balanced)')
y_test_pred = classifier.predict(X_test)
visualize_classifier(classifier, X_test, y_test, 'Тестовий набір даних (Balanced)')

class_names = ['Клас-0', 'Клас-1']
print("\nРезультати класифікації на тестових даних:\n")
print(classification_report(y_test, y_test_pred, target_names=class_names, zero_division=0))
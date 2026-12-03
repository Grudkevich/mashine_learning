import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. Загрузка и подготовка данных
# ==========================================
# Задаем имена столбцов, так как в файле abalone.data их нет
column_names = ["Sex", "Length", "Diameter", "Height", "Whole_weight",
                "Shucked_weight", "Viscera_weight", "Shell_weight", "Rings"]

# Загружаем данные (файл без заголовков, разделитель - запятая)
df = pd.read_csv('abalone.data', names=column_names)

# Преобразуем целевую переменную (Rings) в 3 класса, как рекомендовано в abalone.names
def map_rings(rings):
    if rings <= 8:
        return 0  # Класс 0: молодые
    elif rings <= 10:
        return 1  # Класс 1: средние
    else:
        return 2  # Класс 2: старые

df['AgeClass'] = df['Rings'].apply(map_rings)
df = df.drop('Rings', axis=1) # Удаляем исходный числовой признак

# Отделяем признаки от целевой переменной
X = df.drop('AgeClass', axis=1)
y = df['AgeClass']

# 2. Разделение на Train, Validation и Test
# Сначала отделяем 20% на тест
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Затем от оставшихся 80% отделяем 25% на валидацию (это 20% от изначального объема)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"Размеры выборок:\nTrain: {X_train.shape[0]}\nValidation: {X_val.shape[0]}\nTest: {X_test.shape[0]}")

# 3. Масштабирование признаков (Preprocessing)
# Числовые и категориальные признаки
numeric_features = ["Length", "Diameter", "Height", "Whole_weight",
                    "Shucked_weight", "Viscera_weight", "Shell_weight"]
categorical_features = ["Sex"]

# Создаем трансформер для масштабирования чисел и кодирования категорий
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features) # drop='first' избегает ловушки мультиколлинеарности
    ])

# 4. Обучение Perceptron и подбор параметров
print("\n--- Подбор параметров для Perceptron ---")
perceptron_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', Perceptron(random_state=42))
])

# Сетка параметров: коэффициент обучения (eta0), регуляризация (alpha), штраф (penalty)
perceptron_params = {
    'classifier__eta0': [0.01, 0.1, 1.0],
    'classifier__alpha': [0.0001, 0.001, 0.01],
    'classifier__penalty': [None, 'l2']
}

perceptron_grid = GridSearchCV(perceptron_pipeline, perceptron_params, cv=3, scoring='accuracy', n_jobs=-1)
perceptron_grid.fit(X_train, y_train)
print("Лучшие параметры:", perceptron_grid.best_params_)

# 5. Обучение MLPClassifier и подбор параметров
print("\n--- Подбор параметров для MLPClassifier ---")
mlp_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', MLPClassifier(random_state=42, max_iter=1000))
])

# Сетка параметров: коэффициент обучения (learning_rate_init), регуляризация (alpha), оптимизатор (solver)
mlp_params = {
    'classifier__learning_rate_init': [0.001, 0.01],
    'classifier__alpha': [0.0001, 0.001, 0.01],
    'classifier__solver': ['adam', 'sgd']
}

mlp_grid = GridSearchCV(mlp_pipeline, mlp_params, cv=3, scoring='accuracy', n_jobs=-1)
mlp_grid.fit(X_train, y_train)
print("Лучшие параметры:", mlp_grid.best_params_)

# 6. Финальное обучение и проверка на тесте
# Объединяем Train и Validation для финального обучения
X_train_final = pd.concat([X_train, X_val])
y_train_final = pd.concat([y_train, y_val])

# --- Оценка Perceptron ---
best_perceptron = perceptron_grid.best_estimator_
best_perceptron.fit(X_train_final, y_train_final)
y_pred_perc = best_perceptron.predict(X_test)

print("\n=== РЕЗУЛЬТАТЫ PERCEPTRON НА ТЕСТЕ ===")
print(f"Точность (Accuracy): {accuracy_score(y_test, y_pred_perc):.4f}")
print(classification_report(y_test, y_pred_perc, target_names=['Молодые (0)', 'Средние (1)', 'Старые (2)']))

# --- Оценка MLPClassifier ---
best_mlp = mlp_grid.best_estimator_
best_mlp.fit(X_train_final, y_train_final)
y_pred_mlp = best_mlp.predict(X_test)

print("\n=== РЕЗУЛЬТАТЫ MLPCLASSIFIER НА ТЕСТЕ ===")
print(f"Точность (Accuracy): {accuracy_score(y_test, y_pred_mlp):.4f}")
print(classification_report(y_test, y_pred_mlp, target_names=['Молодые (0)', 'Средние (1)', 'Старые (2)']))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 1. Генерация данных и сохранение в CSV

# Диапазон изменения переменных
x1_min = 10
x1_max = 20

x2_min = -10
x2_max = 15

# Количество строк
n = 1000

# Генерация значений x1 и x2 с помощью linspace
x1 = np.linspace(x1_min, x1_max, n)
x2 = np.linspace(x2_min, x2_max, n)

# Вычисление значений функции
y = 2 * x1**2 + 3 * x2**2

# Создание таблицы pandas
df = pd.DataFrame({
    'x1': x1,
    'x2': x2,
    'y': y
})

# Сохранение в CSV-файл
df.to_csv('data.csv', index=False)

print("Файл data.csv успешно создан.")


# 2. Чтение CSV и построение 2D-графиков

df = pd.read_csv('data.csv')

# Диапазон значений для графиков
x1_d = np.linspace(x1_min, x1_max, 200)
x2_d = np.linspace(x2_min, x2_max, 200)

# График y(x1) при постоянном x2
x2_const = 0

y1 = 2 * x1_d**2 + 3 * x2_const**2

plt.figure(figsize=(8, 5))
plt.plot(x1_d, y1, 'o-', markersize=3, label='y(x1)')
plt.xlabel('x1')
plt.ylabel('y')
plt.title(f'График y(x1) при x2 = {x2_const}')
plt.grid(True)
plt.legend()
plt.show()

# График y(x2) при постоянном x1
x1_const = 0

y2 = 2 * x1_const**2 + 3 * x2_d**2

plt.figure(figsize=(8, 5))
plt.plot(x2_d, y2, 'o-', markersize=3, label='y(x2)')
plt.xlabel('x2')
plt.ylabel('y')
plt.title(f'График y(x2) при x1 = {x1_const}')
plt.grid(True)
plt.legend()
plt.show()


# 3. Среднее, минимальное и максимальное значения

print("\nСтатистика по столбцам:")

for column in ['x1', 'x2', 'y']:
    print(f"\nСтолбец {column}:")
    print(f"Среднее значение: {df[column].mean():.4f}")
    print(f"Минимальное значение: {df[column].min():.4f}")
    print(f"Максимальное значение: {df[column].max():.4f}")


# 4. Фильтрация данных и сохранение в новый CSV

# Оставляем строки, где x1 меньше среднего x1
# ИЛИ x2 меньше среднего x2
mean_x1 = df['x1'].mean()
mean_x2 = df['x2'].mean()

filtered_df = df[
    (df['x1'] < mean_x1) |
    (df['x2'] < mean_x2)
]

# Сохранение отфильтрованных данных
filtered_df.to_csv('filtered_data.csv', index=False)

print("\nФильтрация завершена.")
print(f"Среднее x1: {mean_x1:.4f}")
print(f"Среднее x2: {mean_x2:.4f}")
print(f"Исходное количество строк: {len(df)}")
print(f"Количество отфильтрованных строк: {len(filtered_df)}")
print("Результат сохранён в filtered_data.csv")


# 5. Построение 3D-графика функции

# Создание сетки значений x1 и x2
x1_grid = np.linspace(x1_min, x1_max, 100)
x2_grid = np.linspace(x2_min, x2_max, 100)

X1, X2 = np.meshgrid(x1_grid, x2_grid)

# Вычисление функции на сетке
Y = 2 * X1**2 + 3 * X2**2

# Построение поверхности в отдельном окне
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X1, X2, Y, cmap='viridis',
                edgecolor='none', alpha=0.9)

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
ax.set_title('3D-график функции y = 2*x1^2 + 3*x2^2')

plt.show()

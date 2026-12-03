import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

# 1. Загрузка данных (ваш файл data.txt, 18 столбцов)
# 1..16 — признаки, 17 — GT Compressor decay (цель)
data = np.loadtxt('data.txt')
# X = все 15 других физических признаков, y = T48 (столбец 8, индекс 7)
cols_X = [0,1,2,3,4,5,6,8,9,10,11,12,13,14,15]   # всё, кроме T48
X = data[:, cols_X]
y = data[:, 7]      # T48

print(f"X: {X.shape}, y: {y.shape}")
print(f"y ∈ [{y.min():.4f}, {y.max():.4f}]")

# 2. Ручное разделение
def manual_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_test = int(n * test_size)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

X_train, X_test, y_train, y_test = manual_split(X, y, test_size=0.2)

# 3. Линейная регрессия (как в plot_ols_ridge.html)
lin = LinearRegression().fit(X_train, y_train)

y_tr_pred = lin.predict(X_train)
y_te_pred = lin.predict(X_test)

print("\n=== Линейная регрессия (OLS) ===")
print(f"Train MSE: {mean_squared_error(y_train, y_tr_pred):.6e}  "
      f"R²: {r2_score(y_train, y_tr_pred):.4f}")
print(f"Test  MSE: {mean_squared_error(y_test, y_te_pred):.6e}  "
      f"R²: {r2_score(y_test, y_te_pred):.4f}")

# 4. Полиномиальная регрессия (как в plot_underfitting_overfitting.html)
#    Pipeline: StandardScaler -> PolynomialFeatures -> LinearRegression
degrees = [1, 2]
poly_train_r2, poly_test_r2 = [], []
poly_train_mse, poly_test_mse = [], []
poly_cv_mse, poly_cv_std = [], []

print("\n=== Полиномиальная регрессия ===")
for d in degrees:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=d, include_bias=False)),
        ("lin", LinearRegression()),
    ])
    pipe.fit(X_train, y_train)

    tr_pred = pipe.predict(X_train)
    te_pred = pipe.predict(X_test)
    poly_train_r2.append(r2_score(y_train, tr_pred))
    poly_test_r2.append(r2_score(y_test, te_pred))
    poly_train_mse.append(mean_squared_error(y_train, tr_pred))
    poly_test_mse.append(mean_squared_error(y_test, te_pred))

    # Дополнительно: кросс-валидация как в примере sklearn
    cv = cross_val_score(pipe, X_train, y_train,
                         scoring="neg_mean_squared_error", cv=5)
    poly_cv_mse.append(-cv.mean())
    poly_cv_std.append(cv.std())

    print(f"degree={d}: Train R²={poly_train_r2[-1]:.4f}  "
          f"Test R²={poly_test_r2[-1]:.4f}  "
          f"CV MSE={-cv.mean():.4e}(±{cv.std():.4e})")

# График R² от степени
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(degrees, poly_train_r2, 'o-', label='Train R²')
ax[0].plot(degrees, poly_test_r2, 's-', label='Test R²')
ax[0].set_xlabel('Степень полинома'); ax[0].set_ylabel('R²')
ax[0].set_title('Полиномиальная регрессия: R²'); ax[0].legend(); ax[0].grid(True)

ax[1].semilogy(degrees, poly_train_mse, 'o-', label='Train MSE')
ax[1].semilogy(degrees, poly_test_mse, 's-', label='Test MSE')
ax[1].errorbar(degrees, poly_cv_mse, yerr=poly_cv_std, fmt='^--',
               label='CV MSE', color='gray', alpha=0.7)
ax[1].set_xlabel('Степень полинома'); ax[1].set_ylabel('MSE (log)')
ax[1].set_title('Полиномиальная регрессия: MSE'); ax[1].legend(); ax[1].grid(True, which='both')
plt.tight_layout(); plt.savefig('poly.png', dpi=120); plt.show()

# 5. Регуляризация: Ridge и Lasso
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

alphas = np.logspace(-2, 7, 60)
ridge_tr, ridge_te = [], []
lasso_tr, lasso_te = [], []

for a in alphas:
    r = Ridge(alpha=a).fit(X_train_s, y_train)
    ridge_tr.append(r2_score(y_train, r.predict(X_train_s)))
    ridge_te.append(r2_score(y_test, r.predict(X_test_s)))

    l = Lasso(alpha=a, max_iter=100000).fit(X_train_s, y_train)
    lasso_tr.append(r2_score(y_train, l.predict(X_train_s)))
    lasso_te.append(r2_score(y_test, l.predict(X_test_s)))

best_r = int(np.argmax(ridge_te))
best_l = int(np.argmax(lasso_te))
print("\n=== Регуляризация ===")
print(f"Ridge: best α={alphas[best_r]:.4f}  "
      f"Train R²={ridge_tr[best_r]:.4f}  Test R²={ridge_te[best_r]:.4f}")
print(f"Lasso: best α={alphas[best_l]:.4f}  "
      f"Train R²={lasso_tr[best_l]:.4f}  Test R²={lasso_te[best_l]:.4f}")

# Графики Ridge/Lasso
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].semilogx(alphas, ridge_tr, 'o-', label='Train R²')
ax[0].semilogx(alphas, ridge_te, 's-', label='Test R²')
ax[0].axvline(alphas[best_r], color='red', ls='--', label=f'best α={alphas[best_r]:.3g}')
ax[0].set_xlabel('alpha'); ax[0].set_ylabel('R²')
ax[0].set_title('Ridge: R² от alpha'); ax[0].legend(); ax[0].grid(True, which='both')

ax[1].semilogx(alphas, lasso_tr, 'o-', label='Train R²')
ax[1].semilogx(alphas, lasso_te, 's-', label='Test R²')
ax[1].axvline(alphas[best_l], color='red', ls='--', label=f'best α={alphas[best_l]:.3g}')
ax[1].set_xlabel('alpha'); ax[1].set_ylabel('R²')
ax[1].set_title('Lasso: R² от alpha'); ax[1].legend(); ax[1].grid(True, which='both')
plt.tight_layout(); plt.savefig('regularization.png', dpi=120); plt.show()

# 6. Коэффициенты Ridge/Lasso при лучшем alpha — визуализация
r_best = Ridge(alpha=alphas[best_r]).fit(X_train_s, y_train)
l_best = Lasso(alpha=alphas[best_l], max_iter=100000).fit(X_train_s, y_train)

n_features = len(cols_X)   # = 15, т.к. T48 исключён из X

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].bar(range(n_features), r_best.coef_)
ax[0].set_title(f'Ridge coefficients (α={alphas[best_r]:.3g})')
ax[0].set_xlabel('Признак (0..14)'); ax[0].grid(True, axis='y')

ax[1].bar(range(n_features), l_best.coef_)
ax[1].set_title(f'Lasso coefficients (α={alphas[best_l]:.3g})')
ax[1].set_xlabel('Признак (0..14)'); ax[1].grid(True, axis='y')
plt.tight_layout(); plt.savefig('coefs.png', dpi=120); plt.show()

print("\nНенулевые коэффициенты Lasso:", np.sum(l_best.coef_ != 0), f"из {n_features}")
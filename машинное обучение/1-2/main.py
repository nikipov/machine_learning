import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

# загрузка данных
df = pd.read_csv('household_power_consumption.txt',
                 sep=';', na_values='?', low_memory=False)
# Признаки
cols_features = ['Global_reactive_power', 'Voltage', 'Global_intensity',
                 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
df = df[cols_features + ['Global_active_power']].dropna().astype(float)

df = df.sample(n=20000, random_state=0).reset_index(drop=True)

X = df[cols_features].values
y = df['Global_active_power'].values
print('X:', X.shape, ' y:', y.shape)


# ручное разделение train/test (80/20)
np.random.seed(0)
idx = np.random.permutation(len(X))
n_train = int(0.8 * len(X))
X_train, y_train = X[idx[:n_train]], y[idx[:n_train]]
X_test,  y_test  = X[idx[n_train:]], y[idx[n_train:]]
print('train:', X_train.shape, 'test:', X_test.shape)


# Линейная регрессия
lr = LinearRegression().fit(X_train, y_train)
print('Linear: R2 train = %.4f, test = %.4f' %
      (lr.score(X_train, y_train), lr.score(X_test, y_test)))
print('Linear: MSE train = %.4f, test = %.4f' %
      (mean_squared_error(y_train, lr.predict(X_train)),
       mean_squared_error(y_test,  lr.predict(X_test))))


#Отбор 5 признаков по корреляции с y
corr = [abs(np.corrcoef(X_train[:, i], y_train)[0, 1])
        if X_train[:, i].std() > 0 else 0
        for i in range(X_train.shape[1])]
top = np.argsort(corr)[-5:]
print('Выбранные признаки (индексы):', top,
      '->', [cols_features[i] for i in top])


#Полиномиальная регрессия, степень 1..7
degrees = range(1, 8)
tr, te = [], []
for d in degrees:
    model = make_pipeline(PolynomialFeatures(d),
                          StandardScaler(),
                          LinearRegression())
    model.fit(X_train[:, top], y_train)
    tr.append(model.score(X_train[:, top], y_train))
    te.append(model.score(X_test[:,  top], y_test))
    print('degree %d: R2 train = %.4f, test = %.4f' % (d, tr[-1], te[-1]))

plt.figure()
plt.plot(degrees, tr, 'o-', label='train')
plt.plot(degrees, te, 'o-', label='test')
plt.xlabel('Степень полинома'); plt.ylabel('R2'); plt.legend(); plt.grid()
plt.title('Полиномиальная регрессия')
plt.savefig('poly.png')


#Регуляризация: Ridge и Lasso
alphas = np.logspace(-2, 4, 15)
for name, Reg in [('Ridge', Ridge), ('Lasso', Lasso)]:
    a = alphas if name == 'Ridge' else np.logspace(-4, 0, 15)
    tr, te = [], []
    for al in a:
        model = make_pipeline(
            PolynomialFeatures(2),
            StandardScaler(),
            Reg(alpha=al, max_iter=5000) if name == 'Lasso' else Reg(alpha=al)
        )
        model.fit(X_train, y_train)
        tr.append(model.score(X_train, y_train))
        te.append(model.score(X_test,  y_test))
    best = a[np.argmax(te)]
    print('%s: лучший alpha = %.4g, R2 test = %.4f' % (name, best, max(te)))

    plt.figure()
    plt.semilogx(a, tr, 'o-', label='train')
    plt.semilogx(a, te, 'o-', label='test')
    plt.xlabel('alpha'); plt.ylabel('R2'); plt.legend(); plt.grid()
    plt.title(name)
    plt.savefig(name.lower() + '.png')
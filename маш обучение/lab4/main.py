import os
import sys
import glob
import warnings
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data_")
GRASPS = ["cyl", "hook", "tip", "palm", "spher", "lat"]  # 6 типов хвата
NSEG = 5  # число участков, на которые делится каждая запись


# 1. Признаки ЭМГ для одного канала:
# MAV, RMS, WL, ZC, SSC, STD + MAV и RMS по участкам (форма огибающей)
def channel_features(x, nseg=NSEG):
    feats = [
        np.mean(np.abs(x)),                              # MAV
        np.sqrt(np.mean(x ** 2)),                        # RMS
        np.sum(np.abs(np.diff(x))),                      # WL
        np.count_nonzero(np.diff(np.sign(x))),           # ZC
        np.count_nonzero(np.diff(np.sign(np.diff(x)))),  # SSC
        np.std(x),                                       # STD
    ]
    for part in np.array_split(x, nseg):
        feats += [np.mean(np.abs(part)), np.sqrt(np.mean(part ** 2))]
    return feats


def emg_features(ch1, ch2):
    return channel_features(ch1) + channel_features(ch2)


# 2. Загрузка: один .mat = одна сессия/испытуемый,
# внутри 6 типов хвата по 2 канала, строки — повторения
def load(folder):
    X, y = [], []
    files = sorted(glob.glob(os.path.join(folder, "**", "*.mat"), recursive=True))
    for path in files:
        mat = sio.loadmat(path)
        for label, grasp in enumerate(GRASPS):
            ch1, ch2 = mat[grasp + "_ch1"], mat[grasp + "_ch2"]
            for rep in range(ch1.shape[0]):
                X.append(emg_features(ch1[rep], ch2[rep]))
                y.append(label)
    return np.array(X, dtype=float), np.array(y)


X, y = load(DATA)
print("Записей:", X.shape[0], "| признаков:", X.shape[1])
print("Файлов:", len(glob.glob(os.path.join(DATA, "**", "*.mat"), recursive=True)))
print("По классам:", {g: int(np.sum(y == i)) for i, g in enumerate(GRASPS)})

# 3. Разделение 60% / 20% / 20% (стратифицированное)
X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=1)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=1)

# 4. Масштабирование (обучаем только на train)
sc = StandardScaler().fit(X_train)
X_train = sc.transform(X_train)
X_val = sc.transform(X_val)
X_test = sc.transform(X_test)


def val_acc(model):
    model.fit(X_train, y_train)
    return accuracy_score(y_val, model.predict(X_val))


# 5. Две модели с параметрами по умолчанию
print("\n--- Параметры по умолчанию ---")
for name, model in [("Perceptron", Perceptron(random_state=1)),
                    ("MLP", MLPClassifier(max_iter=500, random_state=1))]:
    model.fit(X_train, y_train)
    print(name, "val =", round(accuracy_score(y_val, model.predict(X_val)), 3),
          "test =", round(accuracy_score(y_test, model.predict(X_test)), 3))

# 6. Эксперименты
# 6.1 коэффициент обучения
lrs = [0.0001, 0.001, 0.01, 0.1, 1]
acc_p_lr = [val_acc(Perceptron(eta0=lr, max_iter=1000,
                               random_state=1)) for lr in lrs]
acc_m_lr = [val_acc(MLPClassifier(learning_rate_init=lr, max_iter=500,
                                  random_state=1)) for lr in lrs]
best_lr_p = lrs[int(np.argmax(acc_p_lr))]
best_lr_m = lrs[int(np.argmax(acc_m_lr))]

# 6.2 параметр регуляризации (при лучшем коэффициенте обучения)
alphas = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10]
acc_p_a = [val_acc(Perceptron(alpha=a, penalty="l2", eta0=best_lr_p,
                              max_iter=1000, random_state=1)) for a in alphas]
acc_m_a = [val_acc(MLPClassifier(alpha=a, learning_rate_init=best_lr_m,
                                 max_iter=500, random_state=1)) for a in alphas]
best_alpha_p = alphas[int(np.argmax(acc_p_a))]
best_alpha_m = alphas[int(np.argmax(acc_m_a))]

# 6.3 функция оптимизации (MLP, при лучших lr и alpha)
solvers = ["sgd", "adam", "lbfgs"]
acc_m_s = [val_acc(MLPClassifier(solver=s, alpha=best_alpha_m,
                                 learning_rate_init=best_lr_m,
                                 max_iter=500, random_state=1)) for s in solvers]
best_solver = solvers[int(np.argmax(acc_m_s))]

print("\n--- Эксперименты ---")
print("learning rate:", lrs)
print("  Perceptron:", np.round(acc_p_lr, 3))
print("  MLP:       ", np.round(acc_m_lr, 3))
print("  лучший lr: Perceptron =", best_lr_p, "| MLP =", best_lr_m)
print("alpha:", alphas)
print("  Perceptron:", np.round(acc_p_a, 3))
print("  MLP:       ", np.round(acc_m_a, 3))
print("  лучшая alpha: Perceptron =", best_alpha_p, "| MLP =", best_alpha_m)
print("solver:", dict(zip(solvers, np.round(acc_m_s, 3))))
print("  лучший solver:", best_solver)

# 7. Графики экспериментов
plt.rcParams.update({"font.size": 14})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
ax[0].semilogx(lrs, acc_p_lr, "o-", label="Perceptron")
ax[0].semilogx(lrs, acc_m_lr, "o-", label="MLP")
ax[0].set_xlabel("коэффициент обучения")
ax[1].semilogx(alphas, acc_p_a, "o-", label="Perceptron")
ax[1].semilogx(alphas, acc_m_a, "o-", label="MLP")
ax[1].set_xlabel("параметр регуляризации alpha")
ax[2].bar(solvers, acc_m_s)
ax[2].set_xlabel("функция оптимизации (MLP)")
ax[2].set_ylim(0, 1.05)
for a in ax:
    a.set_ylabel("accuracy (validation)")
    a.grid(True)
ax[0].legend()
ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(BASE, "experiments.png"), dpi=150)

# 8. Лучшие модели и проверка по тестовой выборке
best_p = Perceptron(eta0=best_lr_p, alpha=best_alpha_p, penalty="l2",
                    max_iter=1000, random_state=1)
best_m = MLPClassifier(learning_rate_init=best_lr_m, alpha=best_alpha_m,
                       solver=best_solver, max_iter=500, random_state=1)

print("\n--- Лучшие модели (тестовая выборка) ---")
for name, model in [("Perceptron", best_p), ("MLP", best_m)]:
    model.fit(X_train, y_train)
    print(name, "| val =", round(accuracy_score(y_val, model.predict(X_val)), 3),
          "| test =", round(accuracy_score(y_test, model.predict(X_test)), 3))

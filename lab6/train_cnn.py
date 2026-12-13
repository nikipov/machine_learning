import io
import json
import os
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
import keras
from keras import layers

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "mnist.npz"
MODEL_PATH = BASE / "cnn_model.keras"
SEED = 42
EPOCHS = 6
BATCH_SIZE = 128

np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_mnist():
    """Загружает MNIST из локального файла data/mnist.npz."""
    if not DATA.exists():
        raise FileNotFoundError(
            f"Не найден {DATA}. Скачайте mnist.npz с "
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz "
            "и положите в папку data."
        )
    with np.load(DATA) as f:
        x_train = f["x_train"]
        y_train = f["y_train"]
        x_test = f["x_test"]
        y_test = f["y_test"]

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    return x_train, y_train, x_test, y_test


def build_model():
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1), name="image"),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1"),
            layers.MaxPooling2D((2, 2), name="pool1"),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2"),
            layers.MaxPooling2D((2, 2), name="pool2"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense1"),
            layers.Dropout(0.5, name="dropout"),
            layers.Dense(10, activation="softmax", name="predictions"),
        ],
        name="mnist_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    epochs = np.arange(1, len(history.history["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    ax.plot(epochs, history.history["accuracy"], "o-", label="Обучение", color="#2E75B6")
    ax.plot(epochs, history.history["val_accuracy"], "s-", label="Валидация", color="#ED7D31")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Точность")
    ax.set_title("Точность CNN на обучающей и валидационной выборках")
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.55)
    ax.legend()
    fig.tight_layout()
    fig.savefig(BASE / "training_accuracy.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    ax.plot(epochs, history.history["loss"], "o-", label="Обучение", color="#2E75B6")
    ax.plot(epochs, history.history["val_loss"], "s-", label="Валидация", color="#ED7D31")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Потери")
    ax.set_title("Функция потерь CNN")
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.55)
    ax.legend()
    fig.tight_layout()
    fig.savefig(BASE / "training_loss.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=200)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("Матрица ошибок на тестовой выборке")
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(BASE / "confusion_matrix.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_samples(x_test, y_test, y_pred):
    idx = np.random.choice(len(x_test), 12, replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(10.0, 7.6), dpi=200)
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(x_test[i].squeeze(), cmap="gray")
        pred = int(np.argmax(y_pred[i]))
        true = int(y_test[i])
        ok = pred == true
        ax.set_title(f"Истина: {true}\nПредсказано: {pred}", fontsize=9,
                     color="#1E7B34" if ok else "#B00020")
        ax.axis("off")
    fig.suptitle("Примеры предсказаний обученной модели", fontsize=12)
    fig.tight_layout()
    fig.savefig(BASE / "sample_predictions.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    print("Загрузка MNIST из", DATA)
    x_train, y_train, x_test, y_test = load_mnist()
    print("Обучающая выборка:", x_train.shape, "Тестовая:", x_test.shape)

    model = build_model()
    buf = io.StringIO()
    model.summary(print_fn=lambda s: buf.write(s + "\n"))
    summary_text = buf.getvalue()
    (BASE / "model_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    t0 = time.time()
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.time() - t0

    # Если ModelCheckpoint не сработал (например, val_accuracy не улучшалась),
    # сохраняем текущую модель принудительно.
    if not MODEL_PATH.exists():
        model.save(MODEL_PATH)

    # Загружаем лучшую сохранённую модель для честной проверки.
    best_model = keras.models.load_model(MODEL_PATH)
    test_loss, test_acc = best_model.evaluate(x_test, y_test, verbose=0)
    y_pred = best_model.predict(x_test, verbose=0)
    y_pred_cls = np.argmax(y_pred, axis=1)

    cm = np.zeros((10, 10), dtype=np.int64)
    for true, pred in zip(y_test, y_pred_cls):
        cm[int(true), int(pred)] += 1

    per_class_acc = {}
    for i in range(10):
        total = int(cm[i].sum())
        per_class_acc[str(i)] = float(cm[i, i] / total) if total else 0.0

    metrics = {
        "dataset": "MNIST",
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "image_shape": [28, 28, 1],
        "classes": 10,
        "epochs_requested": EPOCHS,
        "epochs_completed": int(len(history.history["loss"])),
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "loss": "sparse_categorical_crossentropy",
        "train_seconds": round(float(train_seconds), 2),
        "test_loss": round(float(test_loss), 6),
        "test_accuracy": round(float(test_acc), 6),
        "per_class_accuracy": {k: round(v, 6) for k, v in per_class_acc.items()},
        "total_params": int(best_model.count_params()),
    }

    (BASE / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    history_data = {
        k: [float(x) for x in v] for k, v in history.history.items()
    }
    (BASE / "history.json").write_text(
        json.dumps(history_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_history(history)
    plot_confusion_matrix(cm)
    plot_samples(x_test, y_test, y_pred)

    print("\nИтоговая точность на тесте: %.4f" % test_acc)
    print("Модель сохранена:", MODEL_PATH)
    print("Метрики:", json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

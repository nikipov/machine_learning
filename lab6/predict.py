import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "cnn_model.keras"
DATA_PATH = BASE / "data" / "mnist.npz"
CLASS_NAMES = [str(i) for i in range(10)]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найдена модель {MODEL_PATH}. Сначала запустите train_cnn.py."
        )
    return keras.models.load_model(MODEL_PATH)


def preprocess_image(path, invert="auto"):
    """Преобразует изображение к входу CNN: 28×28, grayscale, [0, 1]."""
    image = Image.open(path).convert("L")
    arr = np.asarray(image, dtype=np.uint8)

    if invert == "auto":
        # MNIST: светлая цифра на тёмном фоне. Если фон светлый — инвертируем.
        if arr.mean() > 127:
            arr = 255 - arr
    elif invert == "yes":
        arr = 255 - arr

    image = Image.fromarray(arr).resize((28, 28), Image.Resampling.LANCZOS)
    arr = np.asarray(image, dtype="float32") / 255.0
    return arr[..., np.newaxis]


def predict_array(model, x):
    probs = model.predict(x[np.newaxis, ...], verbose=0)[0]
    cls = int(np.argmax(probs))
    return cls, float(probs[cls]), probs


def save_prediction_figure(image_path, x, cls, confidence, probs):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=200)
    axes[0].imshow(x.squeeze(), cmap="gray")
    axes[0].set_title("Входное изображение 28×28")
    axes[0].axis("off")

    order = np.argsort(probs)[::-1][:10]
    axes[1].barh([str(i) for i in order][::-1], [probs[i] for i in order][::-1],
                 color="#4472C4")
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Вероятность")
    axes[1].set_title(f"Предсказание: {cls} ({confidence:.2%})")
    axes[1].grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.55)
    fig.tight_layout()
    fig.savefig(BASE / "prediction.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cmd_image(model, image_path, invert):
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    x = preprocess_image(path, invert=invert)
    cls, confidence, probs = predict_array(model, x)
    save_prediction_figure(path, x, cls, confidence, probs)
    print(f"Файл: {path}")
    print(f"Предсказанный класс: {cls}")
    print(f"Уверенность: {confidence:.4f}")
    print("Топ-3 класса:")
    for i in np.argsort(probs)[::-1][:3]:
        print(f"  {i}: {probs[i]:.4f}")
    print(f"Рисунок сохранён: {BASE / 'prediction.png'}")


def _label_from_path(path, root):
    """Пытается определить истинную метку по папке или имени файла."""
    if path.parent != root and path.parent.name.isdigit():
        return int(path.parent.name)
    stem = path.stem
    first = stem.split("_")[0].split("-")[0]
    if first.isdigit() and 0 <= int(first) <= 9:
        return int(first)
    return None


def cmd_dir(model, dir_path, invert):
    root = Path(dir_path)
    if not root.exists():
        raise FileNotFoundError(f"Папка не найдена: {root}")
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        print("В папке не найдено изображений.")
        return

    total = 0
    correct = 0
    rows = []
    for path in files:
        x = preprocess_image(path, invert=invert)
        cls, confidence, _ = predict_array(model, x)
        true = _label_from_path(path, root)
        ok = None if true is None else (cls == true)
        if true is not None:
            total += 1
            correct += int(ok)
        rows.append({
            "file": str(path),
            "true": true,
            "predicted": cls,
            "confidence": round(confidence, 6),
            "correct": ok,
        })
        print(f"{path.name}: предсказано {cls}, уверенность {confidence:.4f}"
              + ("" if true is None else f", истина {true}, {'OK' if ok else 'ОШИБКА'}"))

    summary = {
        "files": len(files),
        "labeled": total,
        "correct": correct,
        "accuracy": round(correct / total, 6) if total else None,
        "rows": rows,
    }
    (BASE / "prediction_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if total:
        print(f"\nТочность на размеченных файлах: {correct}/{total} = {correct/total:.4f}")
    print(f"Отчёт сохранён: {BASE / 'prediction_report.json'}")


def cmd_test(model):
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Не найден {DATA_PATH}")
    with np.load(DATA_PATH) as f:
        x_test = f["x_test"].astype("float32") / 255.0
        y_test = f["y_test"]
    x_test = np.expand_dims(x_test, -1)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    probs = model.predict(x_test, verbose=0)
    pred = np.argmax(probs, axis=1)
    print(f"Тестовая выборка: {len(x_test)} изображений")
    print(f"Loss: {loss:.6f}")
    print(f"Accuracy: {acc:.6f} ({acc*100:.2f} %)")
    print("\nТочность по классам:")
    for c in range(10):
        mask = y_test == c
        class_acc = float((pred[mask] == c).mean())
        print(f"  {c}: {class_acc:.4f}")
    result = {
        "test_samples": int(len(x_test)),
        "test_loss": round(float(loss), 6),
        "test_accuracy": round(float(acc), 6),
        "per_class_accuracy": {
            str(c): round(float((pred[y_test == c] == c).mean()), 6) for c in range(10)
        },
    }
    (BASE / "test_evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Результат сохранён: {BASE / 'test_evaluation.json'}")


def cmd_gui(model):
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
        from PIL import ImageTk
    except Exception as exc:
        print("Не удалось запустить графический интерфейс:", exc)
        print("Используйте режимы --image, --dir или --test.")
        return

    root = tk.Tk()
    root.title("Проверка CNN — MNIST")
    root.geometry("460x520")
    root.resizable(False, False)

    title = tk.Label(root, text="Загрузите изображение цифры", font=("Arial", 13, "bold"))
    title.pack(pady=10)

    image_label = tk.Label(root, text="Изображение не выбрано", bg="#f0f0f0", width=40, height=12)
    image_label.pack(padx=12, pady=6, fill="both")

    result_label = tk.Label(root, text="", font=("Arial", 12), justify="left")
    result_label.pack(pady=8)

    current = {"path": None}

    def choose_file():
        path = filedialog.askopenfilename(
            title="Выберите изображение цифры",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"),
                       ("Все файлы", "*.*")],
        )
        if not path:
            return
        try:
            x = preprocess_image(path, invert="auto")
            cls, confidence, probs = predict_array(model, x)
            current["path"] = path

            preview = Image.open(path).convert("RGB")
            preview.thumbnail((300, 300))
            photo = ImageTk.PhotoImage(preview)
            image_label.configure(image=photo, text="")
            image_label.image = photo

            top3 = ", ".join(
                f"{int(i)} ({probs[i]:.2%})" for i in np.argsort(probs)[::-1][:3]
            )
            result_label.configure(
                text=f"Файл: {Path(path).name}\n"
                     f"Предсказание: {cls}\n"
                     f"Уверенность: {confidence:.2%}\n"
                     f"Топ-3: {top3}"
            )
        except Exception as exc:
            messagebox.showerror("Ошибка", str(exc))

    button = tk.Button(root, text="Выбрать файл…", command=choose_file,
                       font=("Arial", 11), padx=12, pady=6)
    button.pack(pady=8)

    hint = tk.Label(root, text="Поддерживаются PNG, JPG, BMP и другие изображения.\n"
                               "Фон автоматически инвертируется при необходимости.",
                    font=("Arial", 9), fg="#555555", justify="center")
    hint.pack(pady=6)

    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Проверка CNN, обученной на MNIST")
    parser.add_argument("--image", type=str, help="путь к одному изображению")
    parser.add_argument("--dir", type=str, help="папка с изображениями")
    parser.add_argument("--test", action="store_true", help="проверить на тестовой выборке MNIST")
    parser.add_argument("--gui", action="store_true", help="открыть графический интерфейс")
    parser.add_argument("--invert", choices=["auto", "yes", "no"], default="auto",
                        help="инвертировать изображение (по умолчанию auto)")
    args = parser.parse_args()

    if not any([args.image, args.dir, args.test, args.gui]):
        parser.print_help()
        return

    model = load_model()
    if args.image:
        cmd_image(model, args.image, args.invert)
    if args.dir:
        cmd_dir(model, args.dir, args.invert)
    if args.test:
        cmd_test(model)
    if args.gui:
        cmd_gui(model)


if __name__ == "__main__":
    main()

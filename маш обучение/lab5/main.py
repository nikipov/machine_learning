import os
import sys
import re
import html
import time
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.cluster import (KMeans, MiniBatchKMeans, Birch,
                             AgglomerativeClustering, DBSCAN)
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "nysk.xml")
RANDOM_STATE = 1
N_COMPONENTS = 30       # число компонент LSA
SAMPLE_SIZE = 2000      # выборка для silhouette (полная матрица 10k x 10k слишком велика)

# Служебные слова новостных сайтов, не несущие темы
BOILERPLATE = {
    "reuters", "thomson", "products", "copyright", "disclaimer", "newsday",
    "optimum", "comments", "comment", "email", "facebook", "twitter", "share",
    "widgets", "podcasts", "feedback", "ap", "com", "www", "http", "online",
    "photo", "archive", "index", "professional", "handbook", "careers", "print",
}
STOP_WORDS = list(ENGLISH_STOP_WORDS | BOILERPLATE)


# 1. Загрузка и очистка текстов
def clean_text(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)          # HTML-теги
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # ссылки
    text = re.sub(r"[^A-Za-z]+", " ", text)        # только слова
    return text.lower().strip()


def load_documents(path):
    docs = []
    for _, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "document":
            title = (elem.findtext("title") or "").strip()
            summary = (elem.findtext("summary") or "").strip()
            body = (elem.findtext("text") or "").strip()[:2000]
            docs.append(clean_text(title + " " + summary + " " + body))
            elem.clear()
    return docs


# 2. Признаки: TF-IDF -> масштабирование -> LSA -> L2-нормировка
def build_features(docs):
    vectorizer = TfidfVectorizer(
        stop_words=STOP_WORDS, min_df=5, max_df=0.5,
        max_features=20000, ngram_range=(1, 1), sublinear_tf=True)
    X = vectorizer.fit_transform(docs)
    X_scaled = StandardScaler(with_mean=False).fit_transform(X)
    svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
    Z = svd.fit_transform(X_scaled)
    Z = Normalizer().fit_transform(Z)
    return X, Z, vectorizer, svd


def metrics(labels, Z, sample_idx):
    ok = labels != -1
    n_clusters = len(set(labels[ok]))
    noise = int((~ok).sum())
    if n_clusters < 2:
        return {"clusters": n_clusters, "noise": noise, "sil": np.nan,
                "db": np.nan, "ch": np.nan, "sizes": np.array([])}
    idx = sample_idx[ok[sample_idx]]
    sil = silhouette_score(Z[idx], labels[idx])
    db = davies_bouldin_score(Z[ok], labels[ok])
    ch = calinski_harabasz_score(Z[ok], labels[ok])
    sizes = np.bincount(labels[ok])
    return {"clusters": n_clusters, "noise": noise, "sil": sil,
            "db": db, "ch": ch, "sizes": sizes}


def print_metrics(name, m, fit_time=None):
    t = "" if fit_time is None else f" time={fit_time:.1f}s"
    print(f"{name:34s} clusters={m['clusters']:2d} noise={m['noise']:4d} "
          f"sil={m['sil']:.3f} DB={m['db']:.3f} CH={m['ch']:.1f}{t}")


# --- данные ---
t0 = time.time()
docs = load_documents(DATA)
print("Документов:", len(docs), f"(загрузка {time.time() - t0:.1f} c)")
X, Z, vectorizer, svd = build_features(docs)
print("TF-IDF:", X.shape, "| LSA:", Z.shape,
      "| explained variance:", round(svd.explained_variance_ratio_.sum(), 3))

rng = np.random.RandomState(RANDOM_STATE)
sample_idx = rng.choice(len(Z), size=SAMPLE_SIZE, replace=False)

# --- 3. KMeans: выбор числа кластеров ---
ks = list(range(2, 13))
km_sil = []
print("\n--- KMeans: зависимость от k ---")
for k in ks:
    t0 = time.time()
    lab = KMeans(n_clusters=k, init="k-means++", n_init=10,
                 random_state=RANDOM_STATE).fit_predict(Z)
    m = metrics(lab, Z, sample_idx)
    km_sil.append(m["sil"])
    print_metrics(f"k={k}", m, time.time() - t0)
best_k = ks[int(np.argmax(km_sil))]
print("Лучшее k по silhouette:", best_k)

# --- 4. Параметры KMeans при лучшем k ---
print("\n--- KMeans: init и n_init (k=%d) ---" % best_k)
for init in ["k-means++", "random"]:
    for n_init in [1, 5, 10]:
        lab = KMeans(n_clusters=best_k, init=init, n_init=n_init,
                     random_state=RANDOM_STATE).fit_predict(Z)
        print_metrics(f"init={init}, n_init={n_init}", metrics(lab, Z, sample_idx))

# --- 5. MiniBatchKMeans ---
print("\n--- MiniBatchKMeans: зависимость от k (batch_size=512) ---")
mb_sil = []
for k in ks:
    lab = MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=512,
                          random_state=RANDOM_STATE).fit_predict(Z)
    m = metrics(lab, Z, sample_idx)
    mb_sil.append(m["sil"])
    print_metrics(f"k={k}", m)

print("\n--- MiniBatchKMeans: batch_size (k=%d) ---" % best_k)
for bs in [128, 256, 512, 1024, 2048]:
    lab = MiniBatchKMeans(n_clusters=best_k, n_init=10, batch_size=bs,
                          random_state=RANDOM_STATE).fit_predict(Z)
    print_metrics(f"batch_size={bs}", metrics(lab, Z, sample_idx))

# --- 6. Birch ---
print("\n--- Birch: threshold (k=%d) ---" % best_k)
for th in [0.1, 0.3, 0.5]:
    lab = Birch(n_clusters=best_k, threshold=th).fit_predict(Z)
    print_metrics(f"threshold={th}", metrics(lab, Z, sample_idx))

# --- 7. Agglomerative ---
print("\n--- Agglomerative (ward): зависимость от k ---")
ag_sil = []
for k in ks:
    t0 = time.time()
    lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    m = metrics(lab, Z, sample_idx)
    ag_sil.append(m["sil"])
    print_metrics(f"k={k}", m, time.time() - t0)

print("\n--- Agglomerative: linkage (k=%d, выборка 3000) ---" % best_k)
sub = rng.choice(len(Z), size=3000, replace=False)
for link in ["ward", "average", "complete"]:
    if link == "ward":
        lab = AgglomerativeClustering(n_clusters=best_k, linkage=link).fit_predict(Z[sub])
    else:
        lab = AgglomerativeClustering(n_clusters=best_k, linkage=link,
                                      metric="cosine").fit_predict(Z[sub])
    sizes = np.bincount(lab)
    print(f"linkage={link:8s} sil={silhouette_score(Z[sub], lab):.3f} "
          f"maxshare={sizes.max() / len(lab):.2f}")

# --- 8. DBSCAN ---
print("\n--- DBSCAN: eps и min_samples ---")
epss = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
db_sil = {}
for ms in [3, 5, 10]:
    db_sil[ms] = []
    for eps in epss:
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(Z)
        m = metrics(lab, Z, sample_idx)
        db_sil[ms].append(m["sil"])
        print_metrics(f"eps={eps:.2f}, min_samples={ms}", m)

# --- 9. Итоговое сравнение при k=best_k ---
print("\n--- Итоговое сравнение (k=%d) ---" % best_k)
final = {}
final["KMeans"] = KMeans(n_clusters=best_k, init="k-means++", n_init=10,
                         random_state=RANDOM_STATE).fit_predict(Z)
final["MiniBatchKMeans"] = MiniBatchKMeans(n_clusters=best_k, n_init=10, batch_size=512,
                                           random_state=RANDOM_STATE).fit_predict(Z)
final["Birch"] = Birch(n_clusters=best_k, threshold=0.3).fit_predict(Z)
final["Agglomerative"] = AgglomerativeClustering(n_clusters=best_k,
                                                 linkage="ward").fit_predict(Z)
final["DBSCAN"] = DBSCAN(eps=0.7, min_samples=10).fit_predict(Z)
for name, lab in final.items():
    print_metrics(name, metrics(lab, Z, sample_idx))

# --- 10. Топ-слова кластеров KMeans ---
print("\n--- KMeans: топ-слова кластеров ---")
terms = np.array(vectorizer.get_feature_names_out())
km = final["KMeans"]
for c in range(best_k):
    mean_tfidf = np.asarray(X[km == c].mean(axis=0)).ravel()
    top = terms[np.argsort(mean_tfidf)[-10:][::-1]]
    print(f"{c} ({np.sum(km == c):4d}):", " ".join(top))

# --- 11. Графики ---
fig, ax = plt.subplots(2, 2, figsize=(14, 9))

ax[0, 0].plot(ks, km_sil, "o-", label="KMeans")
ax[0, 0].plot(ks, mb_sil, "s-", label="MiniBatchKMeans")
ax[0, 0].plot(ks, ag_sil, "^-", label="Agglomerative (ward)")
ax[0, 0].set_xlabel("число кластеров k")
ax[0, 0].set_ylabel("silhouette")
ax[0, 0].set_title("Зависимость silhouette от k")
ax[0, 0].legend()
ax[0, 0].grid(True)

for ms in db_sil:
    ax[0, 1].plot(epss, db_sil[ms], "o-", label=f"min_samples={ms}")
ax[0, 1].set_xlabel("eps")
ax[0, 1].set_ylabel("silhouette")
ax[0, 1].set_title("DBSCAN")
ax[0, 1].legend()
ax[0, 1].grid(True)

sizes = np.bincount(km)
ax[1, 0].bar(range(best_k), sizes)
ax[1, 0].set_xlabel("кластер")
ax[1, 0].set_ylabel("число документов")
ax[1, 0].set_title(f"Размеры кластеров KMeans (k={best_k})")
ax[1, 0].grid(True, axis="y")

P = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z)
ax[1, 1].scatter(P[:, 0], P[:, 1], c=km, cmap="tab10", s=5, alpha=0.6)
ax[1, 1].set_xlabel("PC1")
ax[1, 1].set_ylabel("PC2")
ax[1, 1].set_title(f"KMeans (k={best_k}) в пространстве PCA")

plt.tight_layout()
plt.savefig(os.path.join(BASE, "experiments.png"), dpi=150)

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
for a, name in zip(ax.ravel(), ["KMeans", "MiniBatchKMeans", "Birch", "Agglomerative"]):
    a.scatter(P[:, 0], P[:, 1], c=final[name], cmap="tab10", s=5, alpha=0.6)
    a.set_title(name)
    a.set_xlabel("PC1")
    a.set_ylabel("PC2")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "clusters_pca.png"), dpi=150)

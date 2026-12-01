"""
EXERCISE 2.2 - Clustering the audio WITHOUT using the labels
DSCI 101 Final Exam

Task 1: K-Means      Task 2: DBSCAN      Task 3: Agglomerative

The labels ("barbie" / "puppy") are hidden from every algorithm.
They are used ONLY afterwards, to score how well each algorithm did.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from scipy.cluster.hierarchy import dendrogram, linkage

RANDOM_STATE = 42

# ---------------------------------------------------------------
# 1. Load the features saved by audio_classification.py
# ---------------------------------------------------------------
X = np.load("features.npy")
y_true = np.load("labels.npy")        # kept aside, NOT given to any model
print(f"Loaded {X.shape[0]} clips x {X.shape[1]} features")
print(f"True classes: {np.bincount(y_true)}  (class 0, class 1)")

X_scaled = StandardScaler().fit_transform(X)

# A 2-D version, used only for drawing the pictures
X_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)

# ---------------------------------------------------------------
# 2. Choose DBSCAN's eps from the data instead of guessing
#    DBSCAN groups points that have at least `min_samples` neighbours
#    within a radius `eps`. The right eps depends on how far apart the
#    points actually are, so we measure that first.
# ---------------------------------------------------------------
K = 4
dist, _ = NearestNeighbors(n_neighbors=K).fit(X_scaled).kneighbors(X_scaled)
kth_distances = np.sort(dist[:, K - 1])
EPS = float(np.percentile(kth_distances, 50))      # the median, near the elbow

print(f"\nk-distance: min {kth_distances.min():.1f}, "
      f"median {np.median(kth_distances):.1f}, max {kth_distances.max():.1f}")
print(f"--> using eps = {EPS:.1f} for DBSCAN (chosen from the data, not guessed)")

plt.figure(figsize=(7, 4))
plt.plot(kth_distances)
plt.axhline(EPS, color="red", ls="--", label=f"eps chosen = {EPS:.1f}")
plt.xlabel("points, sorted")
plt.ylabel(f"distance to the {K}th nearest neighbour")
plt.title("k-distance plot: the elbow is a good eps for DBSCAN")
plt.legend()
plt.tight_layout()
plt.savefig("fig7_dbscan_eps.png", dpi=150)
print("Saved fig7_dbscan_eps.png")

# ---------------------------------------------------------------
# 3. Run the three clustering methods
# ---------------------------------------------------------------
algorithms = {
    "K-Means": KMeans(
        n_clusters=2,        # K-Means must be told how many groups to find
        n_init=10,           # restarts from different seeds, keeps the best
        random_state=RANDOM_STATE,
    ),
    "DBSCAN": DBSCAN(
        eps=EPS,             # radius that counts as "close"
        min_samples=3,       # neighbours needed inside eps to form a dense core
    ),
    "Agglomerative": AgglomerativeClustering(
        n_clusters=2,
        linkage="ward",      # merges the pair that least increases variance
    ),
}

results = {}
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))

# panel 0: the ground truth, for comparison only
axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=y_true, cmap="coolwarm", s=40)
axes[0].set_title("TRUE labels (never shown to the models)")
axes[0].set_xticks([]); axes[0].set_yticks([])

for ax, (name, model) in zip(axes[1:], algorithms.items()):
    pred = model.fit_predict(X_scaled)

    n_clusters = len(set(pred) - {-1})      # -1 is DBSCAN's "noise" marker
    n_noise = int(np.sum(pred == -1))

    ari = adjusted_rand_score(y_true, pred)
    nmi = normalized_mutual_info_score(y_true, pred)
    sil = silhouette_score(X_scaled, pred) if n_clusters > 1 else float("nan")

    results[name] = dict(pred=pred, n_clusters=n_clusters, n_noise=n_noise,
                         ari=ari, nmi=nmi, sil=sil)

    ax.scatter(X_2d[:, 0], X_2d[:, 1], c=pred, cmap="viridis", s=40)
    ax.set_title(f"{name}\nclusters={n_clusters}   ARI={ari:.3f}")
    ax.set_xticks([]); ax.set_yticks([])

fig.suptitle("Audio clips clustered without labels (drawn on PCA axes)", fontsize=14)
fig.tight_layout()
fig.savefig("fig5_clustering.png", dpi=150)
print("Saved fig5_clustering.png")

# ---------------------------------------------------------------
# 4. Compare each clustering with the true classes
# ---------------------------------------------------------------
print("\n" + "=" * 70)
print(f"{'Method':<16}{'Clusters':>9}{'Noise':>7}{'ARI':>9}{'NMI':>9}{'Silhouette':>12}")
print("=" * 70)
for name, r in results.items():
    print(f"{name:<16}{r['n_clusters']:>9}{r['n_noise']:>7}"
          f"{r['ari']:>9.3f}{r['nmi']:>9.3f}{r['sil']:>12.3f}")
print("=" * 70)
print("ARI: 1.0 = perfect match with the true classes, 0.0 = random guessing.")

for name, r in results.items():
    print(f"\n{name} -- rows = true class, columns = cluster found:")
    print(pd.crosstab(pd.Series(y_true, name="true"),
                      pd.Series(r["pred"], name="cluster")))

# ---------------------------------------------------------------
# 5. Dendrogram - shows HOW the hierarchical method merged the clips
# ---------------------------------------------------------------
plt.figure(figsize=(12, 5))
Z = linkage(X_scaled, method="ward")
dendrogram(Z, labels=y_true, leaf_font_size=7)
plt.title("Hierarchical clustering dendrogram (leaf number = true class)")
plt.xlabel("audio clip")
plt.ylabel("merge distance")
plt.tight_layout()
plt.savefig("fig6_dendrogram.png", dpi=150)
print("\nSaved fig6_dendrogram.png")

best = max(results, key=lambda n: results[n]["ari"])
print(f"\nClosest to the true classes: {best} (ARI {results[best]['ari']:.3f})")

plt.close("all")
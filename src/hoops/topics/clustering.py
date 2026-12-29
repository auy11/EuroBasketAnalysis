"""Player types: k-means, hierarchical clustering and DBSCAN."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from ..config import SEED
from .common import figure, save
from .preprocessing import FEATURES, impute, player_table

K = 4


def main():
    d = impute(player_table())
    X = StandardScaler().fit_transform(d[FEATURES])

    rows = []
    for k in range(2, 9):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        rows.append({"k": k, "sse": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_, sample_size=3000,
                                                    random_state=SEED)})
    save(pd.DataFrame(rows), "cluster_choice.csv")

    labels = KMeans(K, n_init=10, random_state=SEED).fit_predict(X)
    profile = d.groupby(labels)[FEATURES + ["minutes_per_game", "valuation_per_game"]].mean()
    profile.insert(0, "players", d.groupby(labels).size())
    save(profile.reset_index(names="cluster"), "cluster_profiles.csv")

    other = {
        "Hierarchical (Ward)": AgglomerativeClustering(K).fit_predict(X),
        "DBSCAN": DBSCAN(eps=3.0, min_samples=20).fit_predict(X),
    }
    save(pd.DataFrame([
        {"method": name, "clusters": len(set(lab) - {-1}), "noise_share": (lab == -1).mean(),
         "agreement_with_kmeans_ari": adjusted_rand_score(labels, lab)}
        for name, lab in other.items()]), "cluster_methods.csv")

    xy = PCA(2).fit_transform(X)
    plt.figure(figsize=(7, 5))
    for k in range(K):
        plt.scatter(*xy[labels == k].T, s=5, alpha=0.4, label=f"Cluster {k}")
    plt.xlabel("First principal component")
    plt.ylabel("Second principal component")
    plt.legend(markerscale=3)
    figure("clusters.png")

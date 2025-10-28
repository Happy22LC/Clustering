import numpy as np
#import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score

def intrinsic_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    # if only one cluster or noise-only, metrics can fail and handle robustly.
    uniq = np.unique(labels)
    # must have at least 2 clusters and no all -1 for DBSCAN
    valid = len(uniq[uniq!=-1]) >= 2 if (-1 in uniq) else len(uniq) >= 2
    out = {"silhouette": None, "davies_bouldin": None}
    if valid:
        try:
            out["silhouette"] = float(silhouette_score(X, labels, metric='euclidean'))
        except Exception:
            pass
        try:
            out["davies_bouldin"] = float(davies_bouldin_score(X, labels))
        except Exception:
            pass
    return out

def embed_pca(X: np.ndarray, n_components: int = 2, random_state: int = 42) -> np.ndarray:
    p = PCA(n_components=n_components, random_state=random_state)
    return p.fit_transform(X)

def embed_tsne(X: np.ndarray, random_state: int = 42, perplexity: float = 30.0, n_iter: int = 1000) -> np.ndarray:
    ts = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=random_state, init='pca', learning_rate='auto')
    return ts.fit_transform(X)

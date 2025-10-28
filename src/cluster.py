import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

# Step 6: Clustering Implementation

# n_clusters = desired number of groups
# random_state ensures deterministic results
# n_init='auto' lets sklearn choose optimal restarts (usually 10)

def run_kmeans(X: np.ndarray, k: int = 2, random_state: int = 42) -> np.ndarray:
    km = KMeans(n_clusters=k, random_state=random_state, n_init='auto')
    # fit the model and return the cluster assignment for each point
    return km.fit_predict(X)


def run_agglomerative(X: np.ndarray, linkage: str = 'ward', n_clusters: int = 2) -> np.ndarray:
    # ward linkage requires Euclidean metric and X must be dense
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    return agg.fit_predict(X)

# eps controls the neighborhood
# min_samples controls how dense a cluster
# metric='Euclidean' for standard geometric distance
def run_dbscan(X: np.ndarray, eps: float = 3.0, min_samples: int = 10) -> np.ndarray:
    db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
    return db.fit_predict(X)

"""
Step 6: Clustering Implementation
K-Means clustering on feature matrix X.

Parameters:
    X : np.ndarray
        The feature matrix of shape (n_samples, n_features).
    k : int, default=2
        Number of clusters to form.
    random_state : int, default=42

Returns:
    np.ndarray
        Cluster labels for each sample (0 to k-1).

 Agglomerative or Hierarchical Clustering.

Parameters:
    X : np.ndarray
        Feature matrix (dense array).
    linkage : str, default='ward'
        Linkage criterion that determines how distances between clusters are computed.
        Options: 'ward', 'average', 'complete', 'single'
        Note: 'ward' requires Euclidean distances.
    n_clusters : int, default=2
        The number of clusters to find.

Returns:
    np.ndarray
        Cluster labels for each sample.

 DBSCAN clustering.

 Parameters:
     X : np.ndarray
         Feature matrix (can be high-dimensional).
     eps : float, default=3.0
         The maximum distance between two sample considered as neighbors.
     min_samples : int, default=10
         Minimum number of points required to form a dense region (cluster).

 Returns:
     np.ndarray
         Cluster labels for each sample.
         Note: -1 label represents noise (points not belonging to any cluster).
 """
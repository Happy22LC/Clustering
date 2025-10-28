import os, glob
import numpy as np

# project root (one level up from /src)
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = os.path.join(PROJ, "outputs")

# pick the latest xray_* run folder automatically
runs = sorted(glob.glob(os.path.join(OUT_ROOT, "xray_*")), key=os.path.getmtime)
if not runs:
    raise SystemExit(f"No runs found under: {OUT_ROOT}")
RUN_DIR = runs[-1]

print("Using run dir:", RUN_DIR)

# helper to load and describe an .npy file
def show_npy(name):
    path = os.path.join(RUN_DIR, name)
    if not os.path.exists(path):
        print(f"Missing: {path}")
        return
    arr = np.load(path)
    print(f"{name}: shape={arr.shape}")
    return arr

# inspect arrays
kmeans = show_npy("kmeans_labels.npy")
agglo  = show_npy("agglo_labels.npy")
dbscan = show_npy("dbscan_labels.npy")
X      = show_npy("features.npy")
y      = show_npy("labels.npy")

# quick summaries
if kmeans is not None:
    print("KMeans unique labels:", np.unique(kmeans))
if agglo is not None:
    print("Agglo unique labels:", np.unique(agglo))
if dbscan is not None:
    print("DBSCAN unique labels:", np.unique(dbscan))
if X is not None:
    print("First feature vector (first 10 vals):", X[0][:10])

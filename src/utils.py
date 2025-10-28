import os
import json
from datetime import datetime
import matplotlib.pyplot as plt

# create directories dor output and files
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path

#rceate a new subfolder with a timestamp
def timestamped_subdir(root: str, prefix: str = "run") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(root, f"{prefix}_{ts}")
    ensure_dir(out)
    return out

# save parameters or metadata in human-readable format
def save_json(d: dict, path: str):
    with open(path, "w") as f:
        json.dump(d, f, indent=2)

#create and save  2D scatter plot
def save_scatter_2d(X2d, labels, title, path):
    plt.figure(figsize=(7,6))
    if labels is None:
        plt.scatter(X2d[:,0], X2d[:,1], s=10)
    else:
        # plot each label separately for clarity without forcing colors
        unique_lbls = sorted(set(labels))
        for lb in unique_lbls:
            mask = (labels == lb)
            plt.scatter(X2d[mask,0], X2d[mask,1], s=10, label=f"Cluster {lb}")
        plt.legend(loc="best", fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

import os
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

from data import load_xray_paths_and_labels, read_gray_resized
from features import extract_feature_vector
from cluster import run_kmeans, run_agglomerative, run_dbscan
from evaluation import intrinsic_metrics, embed_pca, embed_tsne
from utils import ensure_dir, timestamped_subdir, save_json, save_scatter_2d


def build_features(paths, img_size, hist_bins, hog_cell, hog_block, hog_bins, lbp_radius, lbp_points, n_jobs=1):
    def one(p):
        # load and standardize image (grayscale + resize)
        img = read_gray_resized(p, img_size)
        # extract the unified feature vector for this image
        return extract_feature_vector(img, hist_bins, hog_cell, hog_block, hog_bins, lbp_radius, lbp_points)

    # Serial vs parallel extraction
    if n_jobs == 1:
        feats = [one(p) for p in paths]
    else:
        feats = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(one)(p) for p in paths)
    # Stack all 1D vectors into a 2D feature matrix
    X = np.vstack(feats).astype(np.float32)
    return X

def main():
    # Argument parsing
    ap = argparse.ArgumentParser(description="X-Ray Clustering Pipeline")
    ap.add_argument("--data_root", required=True, help="Path to Kaggle chest_xray root")
    ap.add_argument("--out_dir", default="outputs", help="Output root directory")
    ap.add_argument("--img_size", nargs=2, type=int, default=[256, 256], help="Resize WxH")
    ap.add_argument("--k", type=int, default=2, help="K for KMeans and Agglomerative")
    ap.add_argument("--linkage", type=str, default="ward", choices=["ward","average","complete","single"], help="Agglomerative linkage")
    ap.add_argument("--dbscan_eps", type=float, default=3.0)
    ap.add_argument("--dbscan_min_samples", type=int, default=10)
    ap.add_argument("--use_tsne", action="store_true", help="Also compute t-SNE embeddings (slower)")
    # Feature extraction hyperparameters
    ap.add_argument("--hist_bins", type=int, default=256)
    ap.add_argument("--hog_cell", nargs=2, type=int, default=[8,8])
    ap.add_argument("--hog_block", nargs=2, type=int, default=[2,2])
    ap.add_argument("--hog_bins", type=int, default=9)
    ap.add_argument("--lbp_radius", type=int, default=1)
    ap.add_argument("--lbp_points", type=int, default=8)
    ap.add_argument("--n_jobs", type=int, default=1, help="Parallelism for feature extraction")
    args = ap.parse_args()

    # create output run folder with timestamp
    out_root = ensure_dir(args.out_dir)
    run_dir = timestamped_subdir(out_root, prefix="xray")
    print(f" Information :- Writing artifacts to {run_dir}")

    # 1) Data acquisition
    paths, y = load_xray_paths_and_labels(args.data_root)
    print(f" Information :- Found {len(paths)} images")
    if len(paths) == 0:
        raise SystemExit("No images found. Check --data_root path.")

    # 2 , 3) Preprocess and Feature extraction
    img_size = (args.img_size[0], args.img_size[1])
    X = build_features(paths, img_size, args.hist_bins, tuple(args.hog_cell), tuple(args.hog_block),
                       args.hog_bins, args.lbp_radius, args.lbp_points, n_jobs=args.n_jobs)
    #save raw features for transparency
    np.save(os.path.join(run_dir, "features_raw.npy"), X)

    # 4) Normalization
    # standardize features to zero mean so Euclidean distances are not dominated by any single descriptor scale.
    scaler = StandardScaler()
    Xn = scaler.fit_transform(X)
    np.save(os.path.join(run_dir, "features.npy"), Xn)
    np.save(os.path.join(run_dir, "labels.npy"), y)

    # save run configuration so metric can traced back
    params = {
        "img_size": img_size,
        "hist_bins": args.hist_bins,
        "hog_cell": args.hog_cell,
        "hog_block": args.hog_block,
        "hog_bins": args.hog_bins,
        "lbp_radius": args.lbp_radius,
        "lbp_points": args.lbp_points,
        "k": args.k,
        "linkage": args.linkage,
        "dbscan_eps": args.dbscan_eps,
        "dbscan_min_samples": args.dbscan_min_samples,
        "use_tsne": bool(args.use_tsne),
        "n_jobs": args.n_jobs
    }
    save_json(params, os.path.join(run_dir, "run_params.json"))

    # 5 and 6) Clustering
    # All sklearn algorithms below use Euclidean distance by default for these settings.
    kmeans_labels = run_kmeans(Xn, k=args.k)
    np.save(os.path.join(run_dir, "kmeans_labels.npy"), kmeans_labels)

    agglo_labels = run_agglomerative(Xn, linkage=args.linkage, n_clusters=args.k)
    np.save(os.path.join(run_dir, "agglo_labels.npy"), agglo_labels)

    dbscan_labels = run_dbscan(Xn, eps=args.dbscan_eps, min_samples=args.dbscan_min_samples)
    np.save(os.path.join(run_dir, "dbscan_labels.npy"), dbscan_labels)

    # 7) Evaluation: metrics and visualization
    # Intrinsic metrics (do not use ground truth). These quantify separation or compactness.
    rows = []
    for name, labels in [("kmeans", kmeans_labels), ("agglomerative", agglo_labels), ("dbscan", dbscan_labels)]:
        m = intrinsic_metrics(Xn, labels)
        rows.append({"method": name, **m})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, "metrics.csv"), index=False)
    print(df)

    # PCA visualizations
    # 2D PCA projections with cluster overlays for visual inspection
    Xp = embed_pca(Xn, n_components=2)
    save_scatter_2d(Xp, kmeans_labels, "PCA (KMeans clusters)", os.path.join(run_dir, "pca_scatter_kmeans.png"))
    save_scatter_2d(Xp, agglo_labels, "PCA (Agglomerative clusters)", os.path.join(run_dir, "pca_scatter_agglo.png"))
    save_scatter_2d(Xp, dbscan_labels, "PCA (DBSCAN clusters)", os.path.join(run_dir, "pca_scatter_dbscan.png"))


    # PCA with ground truth overlay (for qualitative, external validation only)
    # Unknown labels (<0) are remapped to 999 so they appear as a separate entry.
    y_vis = y.copy()
    y_vis[y_vis < 0] = 999  # separate code for unknown
    save_scatter_2d(Xp, y_vis, "PCA (Ground truth: 0=NORMAL,1=PNEUMONIA,999=Unknown)", os.path.join(run_dir, "pca_scatter_groundtruth.png"))

    # Dendrogram (Agglomerative)
    from scipy.cluster.hierarchy import linkage, dendrogram
    import matplotlib.pyplot as plt
    print(" Information :- Generating Dendrogram for Agglomerative Clustering...")

    # To avoid blowups on large N, either truncate or subsample
    N = Xn.shape[0]
    if N > 3000:
        # Subsample for readability
        rng = np.random.default_rng(42)
        idx = rng.choice(N, size=1500, replace=False)
        X_for_linkage = Xn[idx]
        suffix = "_sub1500"
    else:
        X_for_linkage = Xn
        suffix = ""

    Z = linkage(X_for_linkage, method=args.linkage)  # 'ward' expects Euclidean
    plt.figure(figsize=(10, 6))
    # Show only top levels for readability
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90.)
    plt.title(f"Dendrogram (linkage = {args.linkage})")
    plt.xlabel("clusters")
    plt.ylabel("Distance")
    dendrogram_path = os.path.join(run_dir, f"dendrogram{suffix}.png")
    plt.tight_layout()
    plt.savefig(dendrogram_path, dpi=300)
    plt.close()
    print(f" Information :- Dendrogram saved to {dendrogram_path}")



    #  t-SNE visualizations (slower but can reveal non-linear structure)
    if args.use_tsne:
        Xt = embed_tsne(Xn)
        save_scatter_2d(Xt, kmeans_labels, "t-SNE (KMeans clusters)", os.path.join(run_dir, "tsne_scatter_kmeans.png"))
        save_scatter_2d(Xt, agglo_labels, "t-SNE (Agglomerative clusters)", os.path.join(run_dir, "tsne_scatter_agglo.png"))
        save_scatter_2d(Xt, dbscan_labels, "t-SNE (DBSCAN clusters)", os.path.join(run_dir, "tsne_scatter_dbscan.png"))
        save_scatter_2d(Xt, y_vis, "t-SNE (Ground truth: 0=NORMAL,1=PNEUMONIA,999=Unknown)", os.path.join(run_dir, "tsne_scatter_groundtruth.png"))

    print(f"DONE! Artifacts saved to: {run_dir}")



if __name__ == "__main__":
    main()

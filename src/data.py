import os
import glob
import cv2
import numpy as np
from typing import List, Tuple

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

def _gather_image_paths(root: str) -> List[str]:
    paths = []
    for split in ["train", "test", "val", "validation"]:
        split_dir = os.path.join(root, split)
        if not os.path.isdir(split_dir):
            continue
        for cls in ["NORMAL", "PNEUMONIA"]:
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for ext in IMG_EXTS:
                paths.extend(glob.glob(os.path.join(cls_dir, ext)))
    # Fallback: if above not found, grab all images under root
    if not paths:
        for ext in IMG_EXTS:
            paths.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))
    paths = sorted(paths)
    return paths

def load_xray_paths_and_labels(root: str) -> Tuple[List[str], np.ndarray]:
    paths = _gather_image_paths(root)
    labels = []
    for p in paths:
        up = p.upper().replace("\\", "/")
        # Infer labels from path segments
        if "/PNEUMONIA/" in up:
            labels.append(1)
        elif "/NORMAL/" in up:
            labels.append(0)
        else:
            # Unknown -> -1 (will be ignored in supervised validation, but kept for clustering)
            labels.append(-1)
    return paths, np.array(labels, dtype=int)

def read_gray_resized(path: str, size: Tuple[int, int]) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img

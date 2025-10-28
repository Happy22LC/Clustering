import numpy as np
import cv2
from skimage.feature import hog, local_binary_pattern

def intensity_hist(img_gray: np.ndarray, bins: int = 256) -> np.ndarray:
    # Histogram over [0,255], normalized to sum=1
    hist = cv2.calcHist([img_gray], [0], None, [bins], [0, 256]).ravel()
    if hist.sum() > 0:
        hist = hist / hist.sum()
    return hist.astype(np.float32)

def hog_descriptor(img_gray: np.ndarray, pixels_per_cell=(8,8), cells_per_block=(2,2), orientations=9) -> np.ndarray:
    # using scikit-image HOG n returns a 1D feature vector
    feat = hog(
        img_gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm='L2-Hys',
        transform_sqrt=True,
        feature_vector=True
    )
    return feat.astype(np.float32)

def lbp_hist(img_gray: np.ndarray, radius: int = 1, n_points: int = 8, bins: int = None) -> np.ndarray:
    # uniform LBP, histogram normalized
    method = 'uniform'
    lbp = local_binary_pattern(img_gray, n_points, radius, method=method)
    if bins is None:
        bins = n_points + 2  # standard for uniform LBP
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins), density=True)
    return hist.astype(np.float32)

def hu_moments(img_gray: np.ndarray) -> np.ndarray:
    # Compute 7 Hu Moments on a binary like image
    norm = cv2.normalize(img_gray.astype(np.float32), None, 0.0, 1.0, cv2.NORM_MINMAX)
    # used a small threshold to reduce noise
    _, bw = cv2.threshold((norm*255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
    m = cv2.moments(bw)
    hu = cv2.HuMoments(m).ravel()
    # log scale transform to compress dynamic range and keep sign
    hu_signed = np.sign(hu) * np.log1p(np.abs(hu))
    return hu_signed.astype(np.float32)

def extract_feature_vector(img_gray: np.ndarray,
                           hist_bins=256,
                           hog_cell=(8,8),
                           hog_block=(2,2),
                           hog_bins=9,
                           lbp_radius=1,
                           lbp_points=8) -> np.ndarray:
    h = intensity_hist(img_gray, bins=hist_bins)
    hhog = hog_descriptor(img_gray, pixels_per_cell=hog_cell, cells_per_block=hog_block, orientations=hog_bins)
    hlbp = lbp_hist(img_gray, radius=lbp_radius, n_points=lbp_points, bins=lbp_points+2)
    hu = hu_moments(img_gray)
    return np.concatenate([h, hhog, hlbp, hu], axis=0)

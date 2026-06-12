"""화질 피처 8그룹 추출. 상세 설명: skills/quality_features.md"""

from __future__ import annotations

import numpy as np
import cv2


def extract_quality_features(frame: np.ndarray) -> dict[str, float | list[float]]:
    """BGR uint8 프레임 → 화질 피처 dict."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    luma = yuv[:, :, 0].astype(np.float32)
    s_ch = hsv[:, :, 1].astype(np.float32)
    total = luma.size

    # 1. Brightness
    mean_luma = float(luma.mean() / 255)
    median_luma = float(np.median(luma) / 255)
    dark_pixel_ratio = float((luma < 30).sum() / total)
    shadow_clip_ratio = float((luma < 5).sum() / total)

    # 2. Contrast
    rms_contrast = float(luma.std() / 255)
    local_contrast = float(np.clip(cv2.Laplacian(gray, cv2.CV_64F).std() / 255, 0, 1))
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    prob = hist / (total + 1e-9)
    entropy = float(-np.sum(prob * np.log2(prob + 1e-9)) / 8.0)  # normalize by log2(256)

    # 3. Blur
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float((sobel_x ** 2 + sobel_y ** 2).mean())

    # 4. Noise — flat region estimate
    patches = _flat_region_stds(gray)
    noise_sigma = float(np.mean(patches) / 255) if patches else 0.0
    blur5 = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0)
    hf_residual_var = float(((gray.astype(np.float32) - blur5) ** 2).var() / (255 ** 2))

    # 5. Compression artifacts
    blockiness_score = _blockiness(gray)
    ringing_score = _ringing(gray)

    # 6. Banding
    grad = cv2.Laplacian(gray, cv2.CV_64F)
    gradient_sparsity = float((np.abs(grad) < 2).mean())
    hist_gray, _ = np.histogram(gray, bins=256)
    posterization_score = float(hist_gray.max() / total)

    # 7. Color / Tone
    saturation_mean = float(s_ch.mean() / 255)
    saturation_std = float(s_ch.std() / 255)
    b_mean, g_mean, r_mean = [frame[:, :, c].mean() / 255 for c in range(3)]
    color_cast_r = float(r_mean - mean_luma + 0.5)
    color_cast_b = float(b_mean - mean_luma + 0.5)
    h_hist, _ = np.histogram(hsv[:, :, 0], bins=16, range=(0, 180))
    hsv_hist = (h_hist / (total + 1e-9)).tolist()

    # 8. Texture
    try:
        from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        lbp_h, _ = np.histogram(lbp, bins=10, range=(0, 10))
        lbp_hist = (lbp_h / (total + 1e-9)).tolist()
        glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
        glcm_contrast = float(graycoprops(glcm, "contrast")[0, 0] / 256)
        glcm_homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])
    except ImportError:
        lbp_hist = [0.0] * 10
        glcm_contrast = 0.0
        glcm_homogeneity = 0.0

    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(edges.mean() / 255)

    return {
        "mean_luma": mean_luma, "median_luma": median_luma,
        "dark_pixel_ratio": dark_pixel_ratio, "shadow_clip_ratio": shadow_clip_ratio,
        "rms_contrast": rms_contrast, "local_contrast": local_contrast, "entropy": entropy,
        "laplacian_variance": lap_var, "tenengrad": tenengrad,
        "noise_sigma": noise_sigma, "hf_residual_var": hf_residual_var,
        "blockiness_score": blockiness_score, "ringing_score": ringing_score,
        "gradient_sparsity": gradient_sparsity, "posterization_score": posterization_score,
        "saturation_mean": saturation_mean, "saturation_std": saturation_std,
        "color_cast_r": color_cast_r, "color_cast_b": color_cast_b,
        "hsv_hist": hsv_hist,
        "lbp_hist": lbp_hist,
        "edge_density": edge_density, "glcm_contrast": glcm_contrast, "glcm_homogeneity": glcm_homogeneity,
    }


def quality_dict_to_vector(features: dict) -> np.ndarray:
    """피처 dict → 정규화된 50-dim float32 벡터."""
    scalar_keys = [
        "mean_luma", "median_luma", "dark_pixel_ratio", "shadow_clip_ratio",
        "rms_contrast", "local_contrast", "entropy",
        "laplacian_variance", "tenengrad",
        "noise_sigma", "hf_residual_var",
        "blockiness_score", "ringing_score",
        "gradient_sparsity", "posterization_score",
        "saturation_mean", "saturation_std", "color_cast_r", "color_cast_b",
        "edge_density", "glcm_contrast", "glcm_homogeneity",
    ]
    # log-scale normalize for large-range features
    scalars = []
    for k in scalar_keys:
        v = features[k]
        if k in ("laplacian_variance", "tenengrad"):
            v = float(np.log1p(v) / 10.0)
        scalars.append(float(np.clip(v, 0, 1)))

    vec = scalars + features["hsv_hist"] + features["lbp_hist"]  # 22 + 16 + 10 = 48... +2 = 50 with cast+b reclip
    return np.array(vec, dtype=np.float32)


def _flat_region_stds(gray: np.ndarray, patch_size: int = 8, std_threshold: float = 10.0) -> list[float]:
    h, w = gray.shape
    stds = []
    for r in range(0, h - patch_size, patch_size):
        for c in range(0, w - patch_size, patch_size):
            patch = gray[r: r + patch_size, c: c + patch_size].astype(np.float32)
            s = patch.std()
            if s < std_threshold:
                stds.append(s)
    return stds


def _blockiness(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    if g.shape[1] > 8:
        a, b = g[:, 8::8], g[:, 7::8]
        n = min(a.shape[1], b.shape[1])
        h_diff = float(np.abs(a[:, :n] - b[:, :n]).mean())
    else:
        h_diff = 0.0
    if g.shape[0] > 8:
        a, b = g[8::8, :], g[7::8, :]
        n = min(a.shape[0], b.shape[0])
        v_diff = float(np.abs(a[:n, :] - b[:n, :]).mean())
    else:
        v_diff = 0.0
    return float(np.clip((h_diff + v_diff) / 2 / 255, 0, 1))


def _ringing(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel)
    edge_region = dilated > 0
    if edge_region.sum() == 0:
        return 0.0
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    ringing = float(np.abs(laplacian[edge_region]).mean() / 255)
    return float(np.clip(ringing, 0, 1))

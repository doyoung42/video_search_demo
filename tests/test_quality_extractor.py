import numpy as np
import pytest

from src.indexing.quality_extractor import extract_quality_features, quality_dict_to_vector


@pytest.fixture()
def dummy_frame():
    return np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)


def test_extract_returns_expected_keys(dummy_frame):
    features = extract_quality_features(dummy_frame)
    expected = [
        "mean_luma", "median_luma", "dark_pixel_ratio", "shadow_clip_ratio",
        "rms_contrast", "local_contrast", "entropy",
        "laplacian_variance", "tenengrad",
        "noise_sigma", "hf_residual_var",
        "blockiness_score", "ringing_score",
        "gradient_sparsity", "posterization_score",
        "saturation_mean", "saturation_std", "color_cast_r", "color_cast_b",
        "hsv_hist", "lbp_hist", "edge_density", "glcm_contrast", "glcm_homogeneity",
    ]
    for key in expected:
        assert key in features, f"Missing key: {key}"


def test_vector_shape(dummy_frame):
    features = extract_quality_features(dummy_frame)
    vec = quality_dict_to_vector(features)
    assert vec.dtype == np.float32
    assert vec.ndim == 1


def test_scalar_features_in_range(dummy_frame):
    features = extract_quality_features(dummy_frame)
    for key in ["mean_luma", "dark_pixel_ratio", "rms_contrast", "entropy", "noise_sigma", "blockiness_score"]:
        val = features[key]
        assert 0.0 <= val <= 1.0, f"{key}={val} out of [0,1]"


def test_dark_frame():
    dark = np.zeros((240, 320, 3), dtype=np.uint8)
    features = extract_quality_features(dark)
    assert features["mean_luma"] == pytest.approx(0.0, abs=0.01)
    assert features["dark_pixel_ratio"] == pytest.approx(1.0, abs=0.01)

# Quality Features Reference

화질 피처 8그룹. 모두 `src/indexing/quality_extractor.py`에서 구현.

## 그룹별 계산 방법

### 1. Brightness (밝기)

| 피처 | 계산 | 정규화 |
|---|---|---|
| `mean_luma` | `cv2.cvtColor(frame, BGR2YUV)[:,:,0].mean() / 255` | [0, 1] |
| `median_luma` | `np.median(luma_channel) / 255` | [0, 1] |
| `dark_pixel_ratio` | `(luma < 30).sum() / total_pixels` | [0, 1] |
| `shadow_clip_ratio` | `(luma < 5).sum() / total_pixels` | [0, 1] |

### 2. Contrast (대비)

| 피처 | 계산 | 정규화 |
|---|---|---|
| `rms_contrast` | `luma.std() / 255` | [0, 1] |
| `local_contrast` | `cv2.Laplacian(luma, cv2.CV_64F).std() / 255` | [0, ~0.3] → clip to [0,1] |
| `entropy` | `scipy.stats.entropy(np.histogram(luma, 256)[0] + 1e-9) / np.log(256)` | [0, 1] |

### 3. Blur (블러)

| 피처 | 계산 | 정규화 |
|---|---|---|
| `laplacian_variance` | `cv2.Laplacian(gray, cv2.CV_64F).var()` | log-scale, clip → [0,1] 참고값 |
| `tenengrad` | `(sobel_x**2 + sobel_y**2).mean()` | log-scale normalize |

> 값이 낮을수록 블러. 검색 시 "blurry" 쿼리는 낮은 값 선호.

### 4. Noise (노이즈)

| 피처 | 계산 | 정규화 |
|---|---|---|
| `noise_sigma` | flat region(std < 10인 8x8 패치)에서 `std.mean() / 255` | [0, 1] |
| `hf_residual_var` | `(gray - cv2.GaussianBlur(gray, (5,5), 0)).var() / (255**2)` | [0, 1] |

### 5. Compression Artifacts (압축 열화)

| 피처 | 계산 | 정규화 |
|---|---|---|
| `blockiness_score` | 8x8 그리드 경계에서 horizontal/vertical discontinuity 평균 | [0, 1] |
| `ringing_score` | edge map 근처 undershoot/overshoot 검출 비율 | [0, 1] |

`blockiness_score` 구현 스케치:
```python
h_diff = np.abs(gray[:, 8::8] - gray[:, 7::8]).mean()
v_diff = np.abs(gray[8::8, :] - gray[7::8, :]).mean()
blockiness_score = (h_diff + v_diff) / 2 / 255
```

### 6. Banding / Posterization

| 피처 | 계산 | 정규화 |
|---|---|---|
| `gradient_sparsity` | `(np.abs(grad) < 2).mean()` — 거의 0인 gradient 비율 | [0, 1] |
| `posterization_score` | histogram peak 집중도: `max_bin_count / total_pixels` | [0, 1] |

### 7. Color / Tone

| 피처 | 계산 | 정규화 |
|---|---|---|
| `saturation_mean` | HSV S채널 평균 / 255 | [0, 1] |
| `saturation_std` | HSV S채널 std / 255 | [0, 1] |
| `color_cast_r` | `R_mean/255 - mean_luma` | [-1, 1] → +0.5 shift |
| `color_cast_b` | `B_mean/255 - mean_luma` | 동일 |
| `hsv_hist` | HSV H채널 16-bin 히스토그램 (정규화) | 16-dim vector |

### 8. Texture / Pattern

| 피처 | 계산 | 정규화 |
|---|---|---|
| `lbp_hist` | `skimage.feature.local_binary_pattern(gray, P=8, R=1)` → 10-bin hist | 10-dim vector |
| `edge_density` | `cv2.Canny(gray, 50, 150).mean() / 255` | [0, 1] |
| `glcm_contrast` | `skimage.feature.graycomatrix` → `graycoprops(…, 'contrast')` normalized | [0, 1] |
| `glcm_homogeneity` | `graycoprops(…, 'homogeneity')` | [0, 1] |

## quality_vector 구성

위 피처를 순서대로 concat한 float32 배열.

| 그룹 | 스칼라 피처 수 | 벡터 피처 |
|---|---|---|
| Brightness | 4 | — |
| Contrast | 3 | — |
| Blur | 2 | — |
| Noise | 2 | — |
| Compression | 2 | — |
| Banding | 2 | — |
| Color | 6 | hsv_hist (16-dim) |
| Texture | 3 | lbp_hist (10-dim) |
| **합계** | **24 scalar + 26 vector = 50-dim** | |

> 추후 GLCM distance/energy 추가 시 확장 가능. FAISS 인덱스 재빌드 필요.

## 피처 추출 함수 시그니처

```python
def extract_quality_features(frame: np.ndarray) -> dict[str, float | list[float]]:
    """BGR uint8 프레임 → 화질 피처 dict."""

def quality_dict_to_vector(features: dict) -> np.ndarray:
    """피처 dict → 정규화된 50-dim float32 벡터."""
```

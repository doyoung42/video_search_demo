# Video Search Demo

영상 품질과 의미를 함께 고려하는 시맨틱 검색 시스템. CLIP(ViT-B/32) 임베딩과 OpenCV 기반 화질 피처를 결합해 자연어 질의로 영상 구간을 찾아낸다.

---

## 빠른 시작

```bash
git clone https://github.com/doyoung42/video_search_demo.git
cd video_search_demo
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

인덱스와 임베딩 파일이 포함되어 있으므로, 영상 파일을 `data/videos/`에 다운로드하면 **즉시 검색**이 가능하다.

---

## 영상 파일 다운로드

아래 링크에서 직접 다운로드 후 `data/videos/` 폴더에 저장한다.

| 파일명 | 크기 | 다운로드 |
|---|---|---|
| `trailer.mp4` | 5.1 MB | 이미 포함됨 |
| `movie.mp4` | 240 MB | [Big Buck Bunny](https://media.w3.org/2010/05/bunny/movie.mp4) |
| `tears_of_steel_720p.mov` | 368 MB | [Tears of Steel 720p](https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov) |

세 영상 모두 [Blender Foundation](https://www.blender.org/about/projects/) Creative Commons 라이선스.

```
data/videos/
├── trailer.mp4                   ← 이미 포함
├── movie.mp4                     ← 위 링크에서 다운로드
└── tears_of_steel_720p.mov       ← 위 링크에서 다운로드
```

---

## 메뉴 구성

```
=== Video Search Demo ===

  0. 검색
  1. 비디오 경로 설정
  2. 단어 목록 관리
  3. 임베딩 실행
  4. 설정 (파라미터)
  5. 초기화
  6. 종료
```

### 0. 검색

자연어로 영상 구간을 찾는다. 검색어를 입력하면 유사한 장면이 점수 순으로 출력된다.

```
검색어 > dark scene with compression artifacts

  #1   trailer.mp4
       data/videos
       00:00:43 ~ 00:00:45  score: 0.62
       matched: dark, sharp, overexposed
```

### 1. 비디오 경로 설정

영상 파일이 있는 디렉토리 경로를 지정한다. 입력 후 인식된 영상 목록이 표시된다.

### 2. 단어 목록 관리

`data/word_bag.json`에 등록된 단어를 확인하고 추가/삭제한다. 단어를 추가하면 다음 임베딩 실행 시 CLIP 텍스트 벡터가 재계산된다.

### 3. 임베딩 실행

설정된 경로의 영상을 분석해 `data/indexes/`에 FAISS 인덱스와 SQLite DB를 생성한다. 이미 인덱싱된 영상은 건너뛰고, 새로 추가된 파일만 처리한다.

### 4. 설정 (파라미터)

| 항목 | 기본값 | 설명 |
|---|---|---|
| fps | 1.0 | 초당 샘플링 프레임 수 |
| window_sec | 2.0 | 세그먼트 길이 (초) |
| stride_sec | 1.0 | 슬라이딩 보폭 (초) |
| top_k_words | 5 | 프레임당 저장할 대표 단어 수 |
| threshold | 0.15 | 검색 점수 하한 |
| top_k | 5 | 기본 반환 결과 수 |
| weight_semantic | 0.4 | 의미 유사도 가중치 |
| weight_keyword | 0.2 | 키워드 가중치 |
| weight_quality | 0.4 | 화질 연관성 가중치 |

### 5. 초기화

비디오 경로, 단어 목록, 임베딩 데이터를 선택적으로 초기화한다.

---

## word_bag.json 구성

`data/word_bag.json`은 검색에 활용할 단어 어휘집이다.

```json
{
  "quality": [
    "blurry", "sharp", "noisy", "dark", "overexposed",
    "low contrast", "color banding", "blocky"
  ],
  "scene": [
    "outdoor", "indoor", "crowd", "action", "close-up"
  ]
}
```

- **quality**: 화질 상태를 묘사하는 단어. 임베딩 시 각 프레임의 화질 피처와 매핑된다.
- **scene**: 장면 내용을 묘사하는 단어. CLIP 시맨틱 매칭에 활용된다.

단어를 추가할 때는 메뉴 2번을 사용하거나 파일을 직접 편집한 뒤 메뉴 3번으로 임베딩을 다시 실행한다.

---

## 예시 검색어 5가지

```
dark scene with compression artifacts
sharp outdoor action sequence
blurry low contrast indoor shot
bright overexposed close-up scene
grainy noisy footage with color banding
```

---

## 기술 구조

| 구성 요소 | 선택 |
|---|---|
| 시맨틱 임베딩 | CLIP ViT-B/32 (512차원) |
| 화질 피처 | OpenCV — 밝기/대비/블러/노이즈/압축/밴딩/색상/텍스처 |
| 벡터 인덱스 | FAISS FlatIP (시맨틱) + FlatL2 (화질) |
| 메타데이터 | SQLite |
| 점수 결합 | `0.4×semantic + 0.2×keyword + 0.4×quality` |

**슬라이딩 윈도우**: 2초 윈도우 / 1초 보폭으로 프레임을 세그먼트로 묶은 뒤, temporal smoothing → 인접 구간 병합 → top-k 반환.

---

## 테스트

```bash
pytest tests/ -v
```

---

## 요구사항

Python 3.10 이상. `requirements.txt` 참고.

FAISS CPU 버전(`faiss-cpu`)은 pip으로 설치된다. conda를 사용하는 경우 `conda install -c conda-forge faiss-cpu`로 대체할 수 있다.

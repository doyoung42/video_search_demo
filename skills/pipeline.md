# Pipeline Reference

## Offline Pipeline (인덱싱)

```
비디오 디렉토리
  │
  ▼ video_processor.py
  프레임 샘플링 (1 fps)
  세그먼트 분할: 2초 윈도우 / 1초 stride
  [seg_0: 0~2s, seg_1: 1~3s, seg_2: 2~4s, ...]
  │
  ├─▶ semantic_extractor.py
  │     CLIP ViT-B/32 image embedding (512-dim)
  │     word_bag 전체와 cosine similarity → top-k 단어 저장
  │
  └─▶ quality_extractor.py
        8그룹 화질 피처 추출 (상세: skills/quality_features.md)
        → quality_vector (정규화된 float 배열)
  │
  ▼ aggregator.py
  세그먼트 내 프레임 피처 집계
    semantic: clip_embedding_mean (mean pooling)
    quality:  각 피처별 mean / std / p10 / p90
  │
  ▼ vector_store.py
  FAISS 듀얼 인덱스에 추가
    semantic.index ← clip_embedding_mean (FlatIP)
    quality.index  ← quality_vector (FlatL2)
  │
  ▼ metadata_db.py
  SQLite segments 테이블에 INSERT
    segment_id, video_path, start_ts, end_ts,
    top_words (JSON), quality_json, semantic_idx, quality_idx
```

## Online Pipeline (검색)

```
자연어 쿼리 (예: "어둡고 블록 노이즈가 심한 장면")
  │
  ▼ query_parser.py
  CLIP text encoding → query_semantic_vec (512-dim)
  word_bag와 cosine similarity → query_keyword_scores
  화질 조건 키워드 파싱 → query_quality_vec (optional)
  │
  ▼ retrieval.py
  semantic.index.search(query_semantic_vec, top_n=200)
  quality.index.search(query_quality_vec, top_n=200)
  두 후보 집합 union
  │
  ▼ fusion.py
  각 후보 세그먼트 점수 계산:
    semantic_score  = cosine_sim(query_semantic_vec, seg_embedding)
    keyword_score   = sum(word_bag_overlap) / len(query_keywords)
    quality_score   = 1 / (1 + L2_dist(query_quality_vec, seg_quality_vec))

    final_score = 0.4 * semantic_score
                + 0.2 * keyword_score
                + 0.4 * quality_score
  │
  ▼ temporal.py
  프레임 단위 점수 → median filter (window=3) → smoothed_scores
  임계값(default 0.5) 이상 연속 구간 병합
  인접 구간 gap ≤ 1초이면 합치기
  │
  결과: List[{video_path, start_ts, end_ts, score, matched_words, quality_reason}]
```

## 점수 가중치 기본값

| 항목 | 가중치 | 비고 |
|---|---|---|
| semantic (CLIP similarity) | 0.4 | 자연어 의미 매칭 |
| keyword (word bag overlap) | 0.2 | 명시적 단어 매칭 |
| quality (quality vector) | 0.4 | 화질 특성 매칭 |

CLI 메뉴 0번 검색 시 사용자가 조정 가능.

## Temporal Smoothing 알고리즘

1. 각 프레임(또는 세그먼트)에 `final_score` 부여
2. `scipy.signal.medfilt(scores, kernel_size=3)` 적용
3. smoothed_score ≥ threshold인 연속 구간 탐색
4. 인접 구간 사이 gap ≤ 1.0초이면 병합
5. 최소 구간 길이 ≥ 1.0초인 경우만 결과에 포함

## 세그먼트 ID 규칙

```
{video_stem}_{start_ts_ms}
예: movie_001_081000  (movie_001.mp4의 81.0초 시작 세그먼트)
```

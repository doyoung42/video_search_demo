# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Video Quality-Aware Semantic Retrieval System. 비디오 DB에서 자연어 설명과 화질 특성 조건을 기반으로 특정 영상 구간(timestamp segment)을 검색한다. 결과는 파일 단위가 아닌 `{video_path, start_ts, end_ts, score, matched_features}` 구간 단위로 반환된다.

## Commands

```bash
# 환경 설정
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 메인 CLI 실행
python main.py

# 테스트
pytest tests/ -v
pytest tests/test_quality_extractor.py -v   # 단일 모듈
```

## Architecture

두 파이프라인으로 분리된다.

**Offline (인덱싱)** — `python main.py` 메뉴 3번:
```
비디오 파일
  → video_processor.py   : 프레임 샘플링 (1fps), 고정 2초 윈도우 / 1초 stride 세그먼트
  → semantic_extractor.py: CLIP ViT-B/32 image embedding + word_bag top-k 매칭
  → quality_extractor.py : 화질 피처 8그룹 추출 (OpenCV)
  → aggregator.py        : 프레임 단위 피처 → 세그먼트 단위 집계 (mean/std/p10/p90)
  → vector_store.py      : FAISS 듀얼 인덱스 저장 (semantic.index / quality.index)
  → metadata_db.py       : SQLite segments 테이블 저장
```

**Online (검색)** — `python main.py` 메뉴 0번:
```
자연어 쿼리
  → query_parser.py : CLIP text embedding + 화질 조건 파싱
  → retrieval.py    : 각 FAISS 인덱스에서 Top-N 후보 독립 추출
  → fusion.py       : Late fusion 점수 결합 (0.4 semantic + 0.2 keyword + 0.4 quality)
  → temporal.py     : 프레임 점수 median smoothing → 연속 구간 병합
  → 결과: {video_path, start_ts, end_ts, score, matched_features}
```

## Key Design Decisions

- **Semantic / Quality FAISS 인덱스는 물리적으로 분리** (`data/indexes/semantic.index`, `data/indexes/quality.index`). 검색 실험 시 각 인덱스를 독립적으로 교체할 수 있다.
- **세그먼트 기준**: 2초 윈도우 / 1초 stride (겹치는 구간 허용). 최종 결과는 temporal.py에서 연속 구간으로 병합.
- **word_bag**: `data/word_bag.json`에 정의된 텍스트 목록. CLIP text embedding을 미리 계산해 `data/word_embeddings.npy`에 캐시. 단어 변경 시 캐시 파일 삭제 후 재인덱싱 필요.
- **모든 파일 경로**: `pathlib.Path` 사용. 문자열 슬래시 하드코딩 금지.
- **멀티프로세싱 guard**: `if __name__ == "__main__":` 필수 (Windows spawn 방식 대응).
- **런타임 상태**: `data/config.yaml` (gitignore됨) — 재실행 시 이전 경로/상태 복원. 없으면 자동 생성. 구조 참고: `data/config.example.yaml`. 설정 로드/저장은 `src/config.py` 단일 모듈을 통해서만 한다.

## Storage Schema

`data/indexes/metadata.db` (SQLite)

```sql
CREATE TABLE segments (
    segment_id    TEXT PRIMARY KEY,
    video_path    TEXT NOT NULL,
    start_ts      REAL NOT NULL,
    end_ts        REAL NOT NULL,
    top_words     TEXT,          -- JSON: [["dark", 0.82], ...]
    quality_json  TEXT,          -- JSON: {"blur_mean": 31, ...}
    semantic_idx  INTEGER,       -- FAISS semantic.index 내 행 번호
    quality_idx   INTEGER        -- FAISS quality.index 내 행 번호
);
```

## Module Map

| 경로 | 역할 |
|---|---|
| `main.py` | CLI 메뉴 진입점 |
| `src/cli/menu.py` | 메뉴 루프, 상태 표시, 입력 처리 |
| `src/cli/display.py` | 검색 결과 포매팅 출력 |
| `src/indexing/video_processor.py` | OpenCV 프레임 추출, 세그먼트 분할 |
| `src/indexing/semantic_extractor.py` | CLIP 임베딩, word bag 유사도 |
| `src/indexing/quality_extractor.py` | 8그룹 화질 피처 계산 |
| `src/indexing/aggregator.py` | 프레임 → 세그먼트 통계 집계 |
| `src/storage/vector_store.py` | FAISS 듀얼 인덱스 CRUD |
| `src/storage/metadata_db.py` | SQLite segments 테이블 CRUD |
| `src/search/query_parser.py` | 쿼리 → semantic/quality 벡터 변환 |
| `src/search/retrieval.py` | 각 인덱스 Top-N 후보 추출 |
| `src/search/fusion.py` | Late fusion 점수 결합 |
| `src/search/temporal.py` | Smoothing, 구간 병합 |

## Reference Docs

- `skills/pipeline.md` — 파이프라인 전체 흐름, 점수 공식, temporal smoothing 알고리즘
- `skills/quality_features.md` — 화질 피처 8그룹 계산 방법, OpenCV 함수 매핑
- `skills/word_bag.md` — word bag 구조, 캐시 전략, 단어 관리 방법
- `research_init.md` — 원본 설계 사양서 (논문 레퍼런스, 시나리오 예시 포함)

# Word Bag Reference

## data/word_bag.json 구조

```json
{
  "quality": [
    "blurry", "sharp", "noisy", "grainy", "low light", "dark",
    "overexposed", "underexposed", "low contrast", "high contrast",
    "washed out", "color banding", "posterized", "blocky",
    "compression artifact", "ringing artifact", "saturated",
    "desaturated", "color cast", "flickering"
  ],
  "scene": [
    "face", "text", "subtitles", "screen recording", "animation",
    "night scene", "indoor", "outdoor", "sky", "water",
    "crowd", "fast motion", "camera shake"
  ]
}
```

카테고리 구분은 메뉴 표시용. 검색 시에는 모든 단어를 flat list로 사용.

## CLIP Text Embedding 캐시

단어 목록이 확정되면 `semantic_extractor.py`가 최초 실행 시 모든 단어의 CLIP text embedding을 계산하여 `data/word_embeddings.npy`에 저장한다.

```
data/word_embeddings.npy  shape: (N_words, 512)  dtype: float32
```

단어 추가/삭제 시 이 파일을 삭제해야 다음 실행 시 재계산된다. 캐시가 없으면 자동 재생성.

## 단어 추가 후 처리

| 변경 | 필요한 후속 작업 |
|---|---|
| 단어 추가 | `data/word_embeddings.npy` 삭제 → 메뉴 3번 재실행 |
| 단어 삭제 | 동일 (인덱스 재빌드 필요) |
| 외부 파일 불러오기 | 동일 |

> 단어만 바꾸고 임베딩을 재실행하지 않으면 이전 단어 기준으로 검색된다.

## 단어 선택 가이드

화질 검색에 특화된 단어와 장면 설명 단어를 균형 있게 유지한다. 너무 추상적인 단어("good", "bad")는 CLIP similarity가 flat해져서 변별력이 낮아진다. 구체적인 시각 특성 단어("blockiness", "grain", "banding")가 효과적이다.

## CLI 메뉴 2번 연동

`src/cli/menu.py`의 word bag 관리 메뉴는 `data/word_bag.json`을 직접 읽고 쓴다. 외부 파일 불러오기는 plain text (줄바꿈 또는 쉼표 구분) 또는 동일 JSON 구조를 지원한다.

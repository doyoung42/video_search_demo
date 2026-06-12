"""검색 결과 터미널 출력 포매팅."""

from __future__ import annotations

import shutil
from pathlib import Path


def _fmt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02}:{m:02}:{s:02}"


def _term_width() -> int:
    return shutil.get_terminal_size(fallback=(100, 24)).columns


def _truncate(text: str, max_len: int) -> str:
    return text if len(text) <= max_len else "..." + text[-(max_len - 3):]


def _wrap_words(words: list[str], prefix: str, max_width: int) -> list[str]:
    """단어 목록을 터미널 폭에 맞춰 여러 줄로 나눈다."""
    lines = []
    current = prefix
    for i, w in enumerate(words):
        chunk = w if i == 0 else ", " + w
        if len(current) + len(chunk) > max_width and current != prefix:
            lines.append(current)
            current = " " * len(prefix) + w
        else:
            current += chunk
    if current.strip():
        lines.append(current)
    return lines


def print_results(results: list[dict]) -> None:
    if not results:
        print("\n  결과 없음.")
        return

    width = _term_width()
    print()
    for i, seg in enumerate(results, 1):
        filename = Path(seg["video_path"]).name
        dir_hint = _truncate(str(Path(seg["video_path"]).parent), width - len(filename) - 10)

        print(f"  #{i:<3} {filename}")
        print(f"       {dir_hint}")
        print(f"       {_fmt_ts(seg['start_ts'])} ~ {_fmt_ts(seg['end_ts'])}  score: {seg['score']:.2f}")

        matched = seg.get("matched_words", [])
        if matched:
            prefix = "       matched: "
            for line in _wrap_words(matched, prefix, width - 2):
                print(line)

        print()

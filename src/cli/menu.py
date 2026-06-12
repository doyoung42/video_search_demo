"""CLI 메뉴 루프 및 상태 관리."""

from __future__ import annotations

import json
from pathlib import Path

from src import config as cfg_mod

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv"}


def _fmt_status(value: str | None, ok: str = "") -> str:
    if value:
        return f"[{ok or value}]"
    return "[미설정]"


def _print_menu(cfg: dict) -> None:
    video_ready = bool(cfg.get("video_dir"))
    word_ready = Path(cfg.get("word_bag_path", "")).exists()
    can_index = video_ready and word_ready
    can_search = cfg_mod.any_indexed(cfg)

    indexed = cfg.get("indexed_videos", {})
    indexed_count = len(indexed)
    last = cfg.get("last_indexed") or "없음"

    sp = cfg.get("search", {})
    ip = cfg.get("index", {})

    print("\n=== Video Search Demo ===\n")
    print(f"  1. 비디오 경로 설정      {_fmt_status(cfg.get('video_dir'))}")
    print(f"  2. 단어 목록 관리")
    print(f"  3. 임베딩 실행           {'[준비됨]' if can_index else '[비디오/단어 설정 필요]'}")
    print()
    if can_search:
        print(f"  0. 검색                  [{indexed_count}개 파일 인덱싱됨 / 마지막: {last}]")
    else:
        print(f"  0. 검색                  [임베딩 완료 후 활성화]")
    print()
    print(f"  4. 설정")
    print(f"       검색: threshold={sp.get('threshold', 0.15)}  gap={sp.get('gap_sec', 1.0)}s  top-k={sp.get('top_k', 10)}")
    print(f"             가중치 semantic={sp.get('weight_semantic', 0.4)}  keyword={sp.get('weight_keyword', 0.2)}  quality={sp.get('weight_quality', 0.4)}")
    print(f"       인덱싱: fps={ip.get('fps', 1.0)}  window={ip.get('window_sec', 2.0)}s  stride={ip.get('stride_sec', 1.0)}s  top-k words={ip.get('top_k_words', 5)}")
    print()
    print("  5. 초기화")
    print("  6. 종료")
    print()


def _menu_set_video(cfg: dict) -> None:
    current = cfg.get("video_dir")
    if current:
        print(f"  현재 경로: {current}")
    path_str = input("비디오 파일 디렉토리 경로 (엔터 = 유지): ").strip()
    if not path_str:
        return
    p = Path(path_str)
    if not p.is_dir():
        print(f"  경로를 찾을 수 없습니다: {p}")
        return
    files = [f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS]
    if not files:
        print(f"  지원 형식({', '.join(sorted(VIDEO_EXTENSIONS))}) 파일이 없습니다.")
        return
    print(f"\n  {len(files)}개 파일 발견:")
    for f in sorted(files)[:10]:
        status = "  [인덱싱됨]" if cfg_mod.is_indexed(cfg, str(f.resolve())) else ""
        print(f"    {f.name}{status}")
    if len(files) > 10:
        print(f"    ... 외 {len(files) - 10}개")
    cfg["video_dir"] = str(p.resolve())
    cfg_mod.save(cfg)
    print("  경로 저장 완료.")


def _menu_manage_words(cfg: dict) -> None:
    word_bag_path = Path(cfg.get("word_bag_path", "data/word_bag.json"))
    if not word_bag_path.exists():
        print("  단어 파일이 없습니다.")
        return

    while True:
        bag: dict = json.loads(word_bag_path.read_text(encoding="utf-8"))
        all_words: list[str] = [w for words in bag.values() for w in words]
        print(f"\n  현재 단어 수: {len(all_words)}개")
        for i, w in enumerate(all_words, 1):
            print(f"    {i:3}. {w}")
        print("\n  a) 단어 추가  b) 단어 삭제  c) 외부 파일 불러오기  d) 돌아가기")
        choice = input("  선택: ").strip().lower()

        if choice == "a":
            raw = input("  추가할 단어 (쉼표 구분): ").strip()
            new_words = [w.strip() for w in raw.split(",") if w.strip()]
            bag.setdefault("custom", []).extend(new_words)
            word_bag_path.write_text(json.dumps(bag, ensure_ascii=False, indent=2), encoding="utf-8")
            _invalidate_word_cache()
            print(f"  {len(new_words)}개 추가됨. 단어가 바뀌었으므로 임베딩 재실행을 권장합니다.")

        elif choice == "b":
            idx_str = input("  삭제할 번호 (쉼표 구분): ").strip()
            try:
                indices = {int(x.strip()) - 1 for x in idx_str.split(",")}
            except ValueError:
                print("  잘못된 입력.")
                continue
            flat = [(cat, w) for cat, words in bag.items() for w in words]
            for i in sorted(indices, reverse=True):
                if 0 <= i < len(flat):
                    cat, w = flat[i]
                    bag[cat].remove(w)
            word_bag_path.write_text(json.dumps(bag, ensure_ascii=False, indent=2), encoding="utf-8")
            _invalidate_word_cache()
            print("  삭제 완료. 임베딩 재실행을 권장합니다.")

        elif choice == "c":
            file_str = input("  파일 경로 (.json 또는 .txt): ").strip()
            fp = Path(file_str)
            if not fp.exists():
                print("  파일을 찾을 수 없습니다.")
                continue
            if fp.suffix == ".json":
                loaded = json.loads(fp.read_text(encoding="utf-8"))
                for cat, words in loaded.items():
                    bag.setdefault(cat, []).extend(words)
            else:
                words = [w.strip() for line in fp.read_text(encoding="utf-8").splitlines() for w in line.split(",") if w.strip()]
                bag.setdefault("custom", []).extend(words)
            word_bag_path.write_text(json.dumps(bag, ensure_ascii=False, indent=2), encoding="utf-8")
            _invalidate_word_cache()
            print("  불러오기 완료. 임베딩 재실행을 권장합니다.")

        elif choice == "d":
            break


def _invalidate_word_cache() -> None:
    cache = Path("data/word_embeddings.npy")
    if cache.exists():
        cache.unlink()


def _menu_run_embedding(cfg: dict, extractor) -> None:
    from src.indexing.video_processor import list_video_files
    from src.indexing.quality_extractor import extract_quality_features, quality_dict_to_vector
    from src.indexing.aggregator import aggregate_frames
    from src.storage.vector_store import VectorStore
    from src.storage.metadata_db import MetadataDB

    video_dir = Path(cfg["video_dir"])
    db_dir = Path(cfg.get("db_dir", "data/indexes"))
    db_dir.mkdir(parents=True, exist_ok=True)

    videos = list_video_files(video_dir)
    print(f"\n  {len(videos)}개 파일 발견\n")

    vector_store = VectorStore(db_dir)
    vector_store.load()
    metadata_db = MetadataDB(db_dir / "metadata.db")
    metadata_db.init_schema()

    for vid_idx, video_path in enumerate(videos, 1):
        abs_path = str(video_path.resolve())
        if cfg_mod.is_indexed(cfg, abs_path):
            info = cfg["indexed_videos"][abs_path]
            ans = input(
                f"  [{vid_idx}/{len(videos)}] {video_path.name} "
                f"— 이미 인덱싱됨 ({info['indexed_at']}, {info['segment_count']}세그먼트). "
                f"재인덱싱? [y/N] "
            ).strip().lower()
            if ans != "y":
                print("  건너뜀.")
                continue
            metadata_db.delete_segments(abs_path)
            cfg_mod.unmark_indexed(cfg, abs_path)

        print(f"  [{vid_idx}/{len(videos)}] {video_path.name} 처리 중...")
        seg_count = _index_single_video(
            video_path, extractor, vector_store, metadata_db,
            extract_quality_features, quality_dict_to_vector, aggregate_frames,
            cfg_params=cfg,
        )
        cfg_mod.mark_indexed(cfg, abs_path, seg_count)
        cfg_mod.save(cfg)
        print(f"  → {seg_count}개 세그먼트 저장됨.")

    vector_store.save()
    print("\n  임베딩 완료.")


def _index_single_video(video_path, semantic, vector_store, metadata_db, extract_quality, quality_to_vec, aggregate, cfg_params=None) -> int:
    from src.indexing.video_processor import sample_frames
    import numpy as np

    ip = cfg_params.get("index", {}) if cfg_params else {}
    fps = ip.get("fps", 1.0)
    window_sec = ip.get("window_sec", 2.0)
    stride_sec = ip.get("stride_sec", 1.0)

    frames_data = list(sample_frames(video_path, fps=fps))
    if not frames_data:
        return 0

    total = len(frames_data)
    frame_features = []
    for i, (ts, frame) in enumerate(frames_data):
        if i % 30 == 0:
            print(f"    프레임 {i + 1}/{total}", end="\r")
        sem_emb, top_words = semantic.extract(frame)
        qual_dict = extract_quality(frame)
        qual_vec = quality_to_vec(qual_dict)
        frame_features.append({"ts": ts, "sem_emb": sem_emb, "top_words": top_words, "qual_dict": qual_dict, "qual_vec": qual_vec})

    print()
    segments = aggregate(frame_features, window_sec=window_sec, stride_sec=stride_sec)

    for seg in segments:
        seg_id = f"{video_path.stem}_{int(seg['start_ts'] * 1000)}"
        abs_path = str(video_path.resolve())
        sem_idx = vector_store.add_semantic(seg["sem_emb_mean"])
        qual_idx = vector_store.add_quality(seg["qual_vec_mean"])
        metadata_db.insert_segment(
            segment_id=seg_id,
            video_path=abs_path,
            start_ts=seg["start_ts"],
            end_ts=seg["end_ts"],
            top_words=json.dumps(seg["top_words"], ensure_ascii=False),
            quality_json=json.dumps(seg["qual_stats"], ensure_ascii=False),
            semantic_idx=sem_idx,
            quality_idx=qual_idx,
        )

    return len(segments)


def _menu_search(cfg: dict, extractor) -> None:
    from src.search.query_parser import parse_query
    from src.search.retrieval import retrieve_candidates
    from src.search.fusion import fuse_scores
    from src.search.temporal import smooth_and_merge
    from src.cli.display import print_results
    from src.storage.vector_store import VectorStore
    from src.storage.metadata_db import MetadataDB

    db_dir = Path(cfg.get("db_dir", "data/indexes"))
    vector_store = VectorStore(db_dir)
    vector_store.load()
    metadata_db = MetadataDB(db_dir / "metadata.db")

    while True:
        query = input("\n검색어 (빈 입력으로 돌아가기): ").strip()
        if not query:
            break
        default_top_k = cfg.get("search", {}).get("top_k", 10)
        top_k_str = input(f"  Top-k [기본 {default_top_k}]: ").strip()
        top_k = int(top_k_str) if top_k_str.isdigit() else default_top_k

        semantic_vec, keyword_scores = parse_query(query, extractor)
        sp = cfg.get("search", {})
        weights = (
            sp.get("weight_semantic", 0.4),
            sp.get("weight_keyword", 0.2),
            sp.get("weight_quality", 0.4),
        )
        candidates = retrieve_candidates(vector_store, metadata_db, semantic_vec, top_n=200)
        scored = fuse_scores(candidates, semantic_vec, keyword_scores,
                             weights=weights, vector_store=vector_store)
        results = smooth_and_merge(scored,
                                   threshold=sp.get("threshold", 0.15),
                                   gap_sec=sp.get("gap_sec", 1.0))
        print_results(results[:top_k])


def _menu_settings(cfg: dict) -> None:
    import copy

    DEFAULT_SEARCH = cfg_mod._DEFAULTS["search"]
    DEFAULT_INDEX  = cfg_mod._DEFAULTS["index"]

    while True:
        sp = cfg.get("search", {})
        ip = cfg.get("index", {})

        print("\n=== 설정 ===\n")
        print("  [검색 파라미터]")
        print(f"  a) threshold     {sp.get('threshold', 0.15):<8}  점수 컷오프 (낮을수록 결과 많아짐)")
        print(f"  b) gap_sec       {sp.get('gap_sec', 1.0):<8}  구간 병합 간격 (초)")
        print(f"  c) top_k         {sp.get('top_k', 10):<8}  기본 반환 결과 수")
        print(f"  d) 가중치        semantic={sp.get('weight_semantic', 0.4)}  keyword={sp.get('weight_keyword', 0.2)}  quality={sp.get('weight_quality', 0.4)}")
        print()
        print("  [인덱싱 파라미터]  (* 변경 후 재인덱싱 필요)")
        print(f"  e) fps           {ip.get('fps', 1.0):<8}  초당 샘플링 프레임 수")
        print(f"  f) window_sec    {ip.get('window_sec', 2.0):<8}  세그먼트 길이 (초)")
        print(f"  g) stride_sec    {ip.get('stride_sec', 1.0):<8}  슬라이딩 보폭 (초)")
        print(f"  h) top_k_words   {ip.get('top_k_words', 5):<8}  프레임당 저장할 top-k 단어 수")
        print()
        print("  r) 기본값 복원   q) 돌아가기")
        print()

        choice = input("  선택: ").strip().lower()

        if choice == "a":
            val = _input_float("threshold (예: 0.15)", sp.get("threshold", 0.15), 0.0, 1.0)
            if val is not None:
                cfg.setdefault("search", {})["threshold"] = val
                cfg_mod.save(cfg)

        elif choice == "b":
            val = _input_float("gap_sec (예: 1.0)", sp.get("gap_sec", 1.0), 0.0, 30.0)
            if val is not None:
                cfg.setdefault("search", {})["gap_sec"] = val
                cfg_mod.save(cfg)

        elif choice == "c":
            val = _input_int("top_k (예: 10)", sp.get("top_k", 10), 1, 100)
            if val is not None:
                cfg.setdefault("search", {})["top_k"] = val
                cfg_mod.save(cfg)

        elif choice == "d":
            print("  semantic + keyword + quality 합이 1.0이 되도록 입력하세요.")
            ws = _input_float(f"  weight_semantic (현재 {sp.get('weight_semantic', 0.4)})", sp.get("weight_semantic", 0.4), 0.0, 1.0)
            wk = _input_float(f"  weight_keyword  (현재 {sp.get('weight_keyword', 0.2)})", sp.get("weight_keyword", 0.2), 0.0, 1.0)
            wq = _input_float(f"  weight_quality  (현재 {sp.get('weight_quality', 0.4)})", sp.get("weight_quality", 0.4), 0.0, 1.0)
            if ws is not None and wk is not None and wq is not None:
                total = ws + wk + wq
                if abs(total - 1.0) > 0.01:
                    print(f"  합계 {total:.2f} — 자동으로 정규화합니다.")
                    ws, wk, wq = ws / total, wk / total, wq / total
                s = cfg.setdefault("search", {})
                s["weight_semantic"] = round(ws, 4)
                s["weight_keyword"]  = round(wk, 4)
                s["weight_quality"]  = round(wq, 4)
                cfg_mod.save(cfg)

        elif choice == "e":
            val = _input_float("fps (예: 1.0)", ip.get("fps", 1.0), 0.1, 30.0)
            if val is not None:
                cfg.setdefault("index", {})["fps"] = val
                cfg_mod.save(cfg)
                print("  * 재인덱싱 필요")

        elif choice == "f":
            val = _input_float("window_sec (예: 2.0)", ip.get("window_sec", 2.0), 0.5, 60.0)
            if val is not None:
                cfg.setdefault("index", {})["window_sec"] = val
                cfg_mod.save(cfg)
                print("  * 재인덱싱 필요")

        elif choice == "g":
            val = _input_float("stride_sec (예: 1.0)", ip.get("stride_sec", 1.0), 0.1, 60.0)
            if val is not None:
                cfg.setdefault("index", {})["stride_sec"] = val
                cfg_mod.save(cfg)
                print("  * 재인덱싱 필요")

        elif choice == "h":
            val = _input_int("top_k_words (예: 5)", ip.get("top_k_words", 5), 1, 20)
            if val is not None:
                cfg.setdefault("index", {})["top_k_words"] = val
                cfg_mod.save(cfg)
                print("  * 재인덱싱 필요")

        elif choice == "r":
            import copy
            cfg["search"] = copy.deepcopy(DEFAULT_SEARCH)
            cfg["index"]  = copy.deepcopy(DEFAULT_INDEX)
            cfg_mod.save(cfg)
            print("  기본값으로 복원됨.")

        elif choice == "q":
            break


def _input_float(prompt: str, current: float, lo: float, hi: float) -> float | None:
    raw = input(f"  {prompt} (엔터 = 유지 [{current}]): ").strip()
    if not raw:
        return None
    try:
        v = float(raw)
        if not (lo <= v <= hi):
            print(f"  범위 오류: {lo} ~ {hi}")
            return None
        return v
    except ValueError:
        print("  숫자를 입력하세요.")
        return None


def _input_int(prompt: str, current: int, lo: int, hi: int) -> int | None:
    raw = input(f"  {prompt} (엔터 = 유지 [{current}]): ").strip()
    if not raw:
        return None
    try:
        v = int(raw)
        if not (lo <= v <= hi):
            print(f"  범위 오류: {lo} ~ {hi}")
            return None
        return v
    except ValueError:
        print("  정수를 입력하세요.")
        return None


def _menu_reset(cfg: dict) -> None:
    print("\n  a) 비디오 경로 초기화")
    print("  b) 단어 목록 기본값 복원")
    print("  c) 임베딩 데이터 전체 삭제")
    print("  d) 특정 파일 인덱싱 기록 삭제")
    print("  e) 돌아가기")
    choice = input("  선택: ").strip().lower()

    if choice == "a":
        cfg["video_dir"] = None
        cfg_mod.save(cfg)
        print("  비디오 경로 초기화 완료.")

    elif choice == "b":
        import shutil
        src = Path("data/word_bag.json")
        shutil.copy(src, src.with_suffix(".json.bak"))
        default_bag = {
            "quality": ["blurry", "sharp", "noisy", "dark", "low contrast", "blocky", "compression artifact", "banding"],
            "scene": ["night scene", "indoor", "outdoor", "face", "text", "camera shake"],
        }
        src.write_text(json.dumps(default_bag, ensure_ascii=False, indent=2), encoding="utf-8")
        _invalidate_word_cache()
        cfg_mod.save(cfg)
        print("  기본값으로 복원. 기존 파일은 .bak으로 보관됨.")

    elif choice == "c":
        confirm = input("  모든 인덱싱 데이터를 삭제합니다. 계속? [y/N] ").strip().lower()
        if confirm == "y":
            db_dir = Path(cfg.get("db_dir", "data/indexes"))
            for f in db_dir.iterdir():
                if f.name != ".gitkeep":
                    f.unlink()
            _invalidate_word_cache()
            cfg["indexed_videos"] = {}
            cfg["last_indexed"] = None
            cfg_mod.save(cfg)
            print("  삭제 완료.")

    elif choice == "d":
        indexed = cfg.get("indexed_videos", {})
        if not indexed:
            print("  인덱싱된 파일이 없습니다.")
            return
        items = list(indexed.items())
        for i, (path, info) in enumerate(items, 1):
            print(f"  {i}. {Path(path).name}  ({info['indexed_at']}, {info['segment_count']}세그먼트)")
        idx_str = input("  삭제할 번호 (쉼표 구분): ").strip()
        try:
            indices = {int(x.strip()) - 1 for x in idx_str.split(",")}
        except ValueError:
            print("  잘못된 입력.")
            return
        from src.storage.metadata_db import MetadataDB
        db_dir = Path(cfg.get("db_dir", "data/indexes"))
        metadata_db = MetadataDB(db_dir / "metadata.db")
        for i in indices:
            if 0 <= i < len(items):
                path, _ = items[i]
                metadata_db.delete_segments(path)
                cfg_mod.unmark_indexed(cfg, path)
                print(f"  {Path(path).name} 기록 삭제됨.")
        cfg_mod.save(cfg)

    elif choice == "e":
        return


def _get_or_init_extractor(cfg: dict, extractor_cache: list) -> object | None:
    """SemanticExtractor를 처음 필요할 때 한 번만 초기화한다.
    torch(CLIP)가 faiss보다 반드시 먼저 import되어야 OpenMP 충돌이 없다."""
    if extractor_cache:
        return extractor_cache[0]
    word_bag_path = Path(cfg.get("word_bag_path", "data/word_bag.json"))
    if not word_bag_path.exists():
        print("  단어 목록 파일이 없습니다. 2번 메뉴를 먼저 설정하세요.")
        return None
    from src.indexing.semantic_extractor import SemanticExtractor
    print("  CLIP 모델 초기화 중... (최초 1회)")
    ex = SemanticExtractor(word_bag_path)
    extractor_cache.append(ex)
    return ex


def run_menu() -> None:
    cfg = cfg_mod.load()
    extractor_cache: list = []  # 최초 1회만 초기화, faiss 보다 먼저

    while True:
        _print_menu(cfg)
        choice = input("선택: ").strip()

        if choice == "1":
            _menu_set_video(cfg)
        elif choice == "2":
            _menu_manage_words(cfg)
            extractor_cache.clear()  # 단어 변경 시 재초기화
        elif choice == "3":
            if not cfg.get("video_dir") or not Path(cfg.get("word_bag_path", "")).exists():
                print("  먼저 비디오 경로(1번)와 단어 목록(2번)을 설정하세요.")
            else:
                ex = _get_or_init_extractor(cfg, extractor_cache)
                if ex:
                    _menu_run_embedding(cfg, ex)
        elif choice == "0":
            if not cfg_mod.any_indexed(cfg):
                print("  임베딩이 완료된 후 검색할 수 있습니다.")
            else:
                ex = _get_or_init_extractor(cfg, extractor_cache)
                if ex:
                    _menu_search(cfg, ex)
        elif choice == "4":
            _menu_settings(cfg)
        elif choice == "5":
            _menu_reset(cfg)
        elif choice == "6":
            cfg_mod.save(cfg)
            print("종료합니다.")
            break
        else:
            print("  올바른 번호를 입력하세요.")

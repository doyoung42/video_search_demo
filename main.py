import os
import sys

# PyTorch(CLIP)와 FAISS가 각각 OpenMP를 링크해 macOS에서 충돌하는 문제 방지.
# 반드시 torch/faiss import 이전에 설정해야 한다.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.cli.menu import run_menu

if __name__ == "__main__":
    run_menu()

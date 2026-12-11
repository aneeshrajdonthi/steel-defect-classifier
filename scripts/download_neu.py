"""Download the NEU surface defect dataset from Kaggle into data/.

    pip install kagglehub
    python scripts/download_neu.py

Needs Kaggle credentials (kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY) if the dataset
asks for them. Any copy of NEU works: if you download it by hand, unzip it anywhere and
point `python -m defectcls.data --root <folder>` at it.
"""
import shutil
import sys
from pathlib import Path

DEFAULT_SLUG = "kaustubhdikshit/neu-surface-defect-database"


def main():
    slug = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SLUG
    import kagglehub

    path = Path(kagglehub.dataset_download(slug))
    dest = Path("data/neu")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(path, dest)
    print(f"NEU dataset copied to {dest.resolve()}")


if __name__ == "__main__":
    main()

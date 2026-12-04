from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download WordNet resources for THMN.")
    parser.add_argument("--output_dir", type=str, default="data/wordnet")
    return parser.parse_args()


def main() -> None:
    try:
        import nltk
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("nltk is required. Install requirements.txt first.") from exc

    output_dir = Path(parse_args().output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    wordnet_ok = nltk.download("wordnet", download_dir=str(output_dir), quiet=False)
    omw_ok = nltk.download("omw-1.4", download_dir=str(output_dir), quiet=False)
    corpora_dir = output_dir / "corpora"
    extracted = {}
    for archive_name in ("wordnet.zip", "omw-1.4.zip"):
        archive_path = corpora_dir / archive_name
        target_dir = corpora_dir / archive_name.replace(".zip", "")
        if archive_path.exists() and not target_dir.exists():
            with ZipFile(archive_path) as zip_file:
                zip_file.extractall(corpora_dir)
        extracted[archive_name] = target_dir.exists()

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "wordnet_downloaded": bool(wordnet_ok),
                "omw_1_4_downloaded": bool(omw_ok),
                "archives_extracted": extracted,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

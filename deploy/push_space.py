"""Publish the Gela website to a free static Hugging Face Space.

The static site in docs/ runs the model in the visitor's browser, so it needs no server (Hugging Face hosts
static Spaces for free; Docker and Gradio Spaces need a paid plan).

    .\\.venv\\Scripts\\python.exe build_static_site.py     (once, creates docs/)
    .\\.venv\\Scripts\\hf.exe auth login                    (once, paste your own token with "write" permission)
    .\\.venv\\Scripts\\python.exe deploy\\push_space.py      (creates YOUR_USERNAME/gela)

The site appears at https://huggingface.co/spaces/YOUR_USERNAME/gela within a minute.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="gela",
                    help="Space name (your logged-in username is added), or USERNAME/SPACE_NAME")
    args = ap.parse_args()
    if not (DOCS / "model" / "gela.onnx").exists():
        raise SystemExit("docs/ is missing: run  .\\.venv\\Scripts\\python.exe build_static_site.py  first")

    api = HfApi()
    if "/" not in args.space:
        args.space = f"{api.whoami()['name']}/{args.space}"   # the account you logged in with
    url = api.create_repo(args.space, repo_type="space", space_sdk="static", exist_ok=True)
    print("Space:", url)
    api.upload_folder(folder_path=DOCS, repo_id=args.space, repo_type="space",
                      ignore_patterns=[".nojekyll"], commit_message="Update Gela website")
    api.upload_file(path_or_fileobj=ROOT / "deploy" / "space_README.md", path_in_repo="README.md",
                    repo_id=args.space, repo_type="space", commit_message="Space card")
    print(f"Done. Open https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()

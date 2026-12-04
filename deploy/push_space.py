"""Upload the Gela website to a Hugging Face Space (Docker), creating the Space if needed.

One-time login (you paste your own Hugging Face access token with "write" permission when asked):
    .\\.venv\\Scripts\\hf.exe auth login
Then:
    .\\.venv\\Scripts\\python.exe deploy\\push_space.py --space YOUR_HF_USERNAME/gela

Hugging Face then builds the container (about 5-10 minutes) and the site appears at
https://huggingface.co/spaces/YOUR_HF_USERNAME/gela
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "Dockerfile", "requirements-web.txt",
    "src/*.py", "website/server.py", "website/static/*",
    "models/best.pt", "models/labels.json",
    "reports/metrics.json", "reports/confidence.json",
    "examples/*.jpg",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="USERNAME/SPACE_NAME, e.g. naznazsami/gela")
    args = ap.parse_args()

    api = HfApi()
    url = api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    print("Space:", url)
    api.upload_folder(folder_path=ROOT, repo_id=args.space, repo_type="space", allow_patterns=FILES,
                      commit_message="Update Gela website")
    api.upload_file(path_or_fileobj=ROOT / "deploy" / "space_README.md", path_in_repo="README.md",
                    repo_id=args.space, repo_type="space", commit_message="Space card")
    print(f"Uploaded. Building now: https://huggingface.co/spaces/{args.space}  (the 'Logs' tab shows progress)")


if __name__ == "__main__":
    main()

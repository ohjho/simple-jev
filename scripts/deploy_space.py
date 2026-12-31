"""Deploy the Space: collect the app and the server code it uses, then upload them.

Run by .github/workflows/deploy-space.yml. The Space gets only the files listed here,
never the whole repository or its git history.

Usage: HF_TOKEN=... HF_USERNAME=... SPACE_NAME=... python scripts/deploy_space.py
       python scripts/deploy_space.py --stage DIR    # only collect the files, no upload
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
SKIP = shutil.ignore_patterns("tests", "__pycache__", "*.pyc", ".*")


def stage(target):
    """Copy everything the Space needs into `target`, with server modules next to app.py."""
    shutil.copytree(ROOT / "space", target, ignore=SKIP, dirs_exist_ok=True)
    for module in (ROOT / "hf-server").glob("*.py"):
        shutil.copy(module, target)
    shutil.copytree(ROOT / "hf-server/clef_native", target / "clef_native", ignore=SKIP)
    shutil.copytree(ROOT / "common", target / "common", ignore=SKIP)
    shutil.copy(ROOT / "LICENSE", target)


def main():
    if sys.argv[1:2] == ["--stage"]:
        stage(Path(sys.argv[2]))
        return
    with tempfile.TemporaryDirectory() as folder:
        stage(Path(folder))
        commit = HfApi(token=os.environ["HF_TOKEN"]).upload_folder(
            repo_id=f"{os.environ['HF_USERNAME']}/{os.environ['SPACE_NAME']}",
            repo_type="space",
            folder_path=folder,
            delete_patterns="*",  # remove Space files that are no longer staged
            commit_message=f"Deploy {os.environ.get('GITHUB_SHA', 'local')[:7]}",
        )
    print("Uploaded:", commit.commit_url)


if __name__ == "__main__":
    main()

"""Deploy the Space: mount its model repos, then make its files match SOURCE.

Run by .github/workflows/deploy-space.yml. Only SOURCE is uploaded, never the whole
repository or its git history.

Usage: HF_TOKEN=... HF_USERNAME=... SPACE_NAME=... python scripts/deploy_space.py
"""
import os
from pathlib import Path

from huggingface_hub import HfApi, Volume

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/zerogpu_probe/space"
# Mounted read-only at /models/<key>. Keep in step with MODELS in the app.
MODELS = {
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "gemma-4-12b": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
}


def mount_key(volume):
    return volume.type, volume.source, volume.revision, volume.mount_path


def main():
    space = f"{os.environ['HF_USERNAME']}/{os.environ['SPACE_NAME']}"
    api = HfApi(token=os.environ["HF_TOKEN"])

    wanted = [Volume(type="model", source=repo, revision=revision, mount_path=f"/models/{key}", read_only=True)
              for key, (repo, revision) in MODELS.items()]
    current = api.get_space_runtime(space).volumes or []
    # Setting volumes replaces them all, so skip it when nothing changed.
    if set(map(mount_key, current)) == set(map(mount_key, wanted)):
        print("Model mounts unchanged")
    else:
        api.set_space_volumes(space, volumes=wanted)
        print("Model mounts set:", ", ".join(v.mount_path for v in wanted))

    commit = api.upload_folder(
        repo_id=space,
        repo_type="space",
        folder_path=SOURCE,
        ignore_patterns=["**/__pycache__/**", "*.pyc"],
        delete_patterns="*",  # remove Space files that are no longer in SOURCE
        commit_message=f"Deploy {os.environ.get('GITHUB_SHA', 'local')[:7]}",
    )
    print("Uploaded:", commit.commit_url)


if __name__ == "__main__":
    main()

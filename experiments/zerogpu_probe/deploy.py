"""Mount the two test models on the Space, then upload the probe app."""
from pathlib import Path

from huggingface_hub import HfApi, Volume

SPACE = "GF-John/simple-jev"
MODELS = {
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "gemma-4-12b": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
}

api = HfApi()
api.set_space_volumes(SPACE, volumes=[
    Volume(type="model", source=repo, revision=revision, mount_path=f"/models/{key}", read_only=True)
    for key, (repo, revision) in MODELS.items()
])
print(api.upload_folder(repo_id=SPACE, repo_type="space", folder_path=Path(__file__).parent / "space",
                        commit_message="Add temporary ZeroGPU probe"))

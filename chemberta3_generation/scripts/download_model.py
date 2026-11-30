from huggingface_hub import snapshot_download
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_NAME = "DeepChem/MoLFormer-c3-1.1B"
MODEL_DIR = PROJECT_DIR / "models" / "chemberta3_molformer_1.1B"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print(f"Downloading: {MODEL_NAME}")
print(f"Destination: {MODEL_DIR.resolve()}")

path = snapshot_download(
    repo_id=MODEL_NAME,
    local_dir=str(MODEL_DIR),
    resume_download=True
)

print("\nDownload complete!")
print("Model location:", path)

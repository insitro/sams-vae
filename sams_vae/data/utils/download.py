import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def download_dataset(url: str, filename: str, force: bool = False) -> str:
    cache_dir = Path(os.environ.get("SAMS_VAE_DATASET_DIR", "datasets"))
    path = cache_dir / filename
    if not force and path.is_file():
        return str(path)

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keep the existing cache readable until the download completes.
    with TemporaryDirectory(dir=cache_dir) as temp_dir:
        temp_path = Path(temp_dir) / filename
        subprocess.run(["aws", "s3", "cp", url, str(temp_path)], check=True)
        temp_path.replace(path)
    return str(path)

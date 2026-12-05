import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from sams_vae.data.norman.download import download_norman_dataset
from sams_vae.data.replogle.download import download_replogle_dataset


@pytest.mark.parametrize(
    ("download", "filename"),
    [(download_norman_dataset, "norman.h5ad"), (download_replogle_dataset, "replogle.h5ad")],
)
def test_dataset_refresh_preserves_cache_on_failure(tmp_path, monkeypatch, download, filename):
    cache = tmp_path / "dataset cache"
    cache.mkdir()
    monkeypatch.setenv("SAMS_VAE_DATASET_DIR", str(cache))
    destination = cache / filename
    destination.write_text("previous")
    run = Mock(side_effect=subprocess.CalledProcessError(1, "aws"))
    monkeypatch.setattr(subprocess, "run", run)
    assert Path(download()) == destination
    run.assert_not_called()

    with pytest.raises(subprocess.CalledProcessError):
        download(force=True)
    assert destination.read_text() == "previous"
    assert list(cache.iterdir()) == [destination]

    def complete_download(args, check):
        assert args[:3] == ["aws", "s3", "cp"]
        assert check
        Path(args[-1]).write_text("refreshed")

    run.side_effect = complete_download
    assert Path(download(force=True)) == destination
    assert destination.read_text() == "refreshed"

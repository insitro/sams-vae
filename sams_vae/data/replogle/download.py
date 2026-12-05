from sams_vae.data.utils.download import download_dataset

REPLOGLE_URL = "s3://insitro-research-2023-sams-vae/data/replogle.h5ad"


def download_replogle_dataset(force: bool = False):
    return download_dataset(REPLOGLE_URL, "replogle.h5ad", force=force)

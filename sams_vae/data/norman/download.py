from sams_vae.data.utils.download import download_dataset

NORMAN_URL = "s3://insitro-research-2023-sams-vae/data/norman.h5ad"


def download_norman_dataset(force: bool = False):
    return download_dataset(NORMAN_URL, "norman.h5ad", force=force)


if __name__ == "__main__":
    download_norman_dataset()

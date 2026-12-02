"""
Download helpers for the CIFAR10 / CIFAR100 metadata files used to build the
concept-based versions of the datasets.

The files come from the Label-free-CBM repository
(https://github.com/Trustworthy-ML-Lab/Label-free-CBM):
    - <cifar>_classes.txt:  task (class) names, in torchvision label order
    - <cifar>_filtered.txt: concept set
"""

import logging
import os

from torchvision.datasets.utils import download_url

logger = logging.getLogger(__name__)

LFCBM_RAW_URL = (
    "https://raw.githubusercontent.com/Trustworthy-ML-Lab/Label-free-CBM/main/data"
)

METADATA_URLS = {
    "classes": LFCBM_RAW_URL + "/{cifar}_classes.txt",
    "filtered": LFCBM_RAW_URL + "/concept_sets/{cifar}_filtered.txt",
}


def ensure_cifar_metadata(cifar_dir, cifar_name):
    """Download `<cifar_name>_classes.txt` and `<cifar_name>_filtered.txt`
    into `cifar_dir` if they are missing.

    Args:
        cifar_dir: folder of the dataset (e.g. DATA_PATH/cifar10)
        cifar_name: 'cifar10' or 'cifar100'
    """
    if cifar_name not in ("cifar10", "cifar100"):
        raise ValueError(f"Unknown CIFAR dataset '{cifar_name}'")

    os.makedirs(cifar_dir, exist_ok=True)
    for kind, url_template in METADATA_URLS.items():
        filename = f"{cifar_name}_{kind}.txt"
        if not os.path.isfile(os.path.join(cifar_dir, filename)):
            url = url_template.format(cifar=cifar_name)
            logger.info(f"Downloading {filename} from {url}")
            download_url(url, cifar_dir, filename=filename)

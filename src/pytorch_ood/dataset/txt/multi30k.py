"""
Much of the code is taken from the baseline-implementation:
https://github.com/hendrycks/outlier-exposure/blob/master/NLP_classification/multi30k/
"""

import logging
import os
from typing import Tuple

import numpy as np
from torch.utils.data import Dataset
from torchvision.datasets.utils import download_url

log = logging.getLogger(__name__)


class Multi30k(Dataset):
    """
    Multi-30k dataset, as used by Hendrycks et al.

    Usually used as OOD data, labels are -1 by default.
    """

    train_url = "https://github.com/hendrycks/outlier-exposure/raw/master/NLP_classification/multi30k/train.txt"
    test_url = "https://raw.githubusercontent.com/hendrycks/outlier-exposure/master/NLP_classification/multi30k/val.txt"

    test_md5 = "8d407ae05dbc61e3e61ffd3a3f9d39fb"
    train_md5 = "094c68794632983239bf1bc1b37282a8"
    train_filename = "m30k-train.txt"
    test_filename = "m30k-test.txt"

    def __init__(self, root, transform=None, target_transform=None, train=True, download=True):
        super(Dataset, self).__init__()
        self.root = os.path.expanduser(root)
        self.transforms = transform
        self.target_transform = target_transform
        self.is_train = train

        if download:
            self._download()

        self._data = self._load_data()

    def _download(self):
        pass

    def _load_data(self) -> Tuple:
        pass

    def _check_integrity(self):
        pass

    def __getitem__(self, index):
        x = self._data[index]
        y = -1

        if self.target_transform:
            y = self.target_transform(y)
        if self.transforms:
            x = self.transforms(x)
        return x, y

    def __len__(self):
        return len(self._data)

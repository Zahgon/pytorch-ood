"""
.. image:: https://img.shields.io/badge/classification-yes-brightgreen?style=flat-square
   :alt: classification badge
.. image:: https://img.shields.io/badge/segmentation-no-red?style=flat-square
   :alt: segmentation badge

..  autoclass:: pytorch_ood.detector.SHE
    :members:
    :inherited-members:
    :show-inheritance:
"""

from typing import TypeVar, Callable

import torch
from pytorch_ood.api import RequiresFittingException
from torch import nn
from torch import Tensor
from torch.utils.data import DataLoader
import logging
from pytorch_ood.utils import extract_features, is_known, TensorBuffer

from ..api import FeaturesDetector, ModelNotSetException

Self = TypeVar("Self")

log = logging.getLogger(__name__)


class SHE(FeaturesDetector):
    """
    Implements Simplified Hopfield Energy from the paper
    *Out-of-Distribution Detection based on In-Distribution Data Patterns Memorization with modern Hopfield Energy*

    For each class, SHE estimates the mean feature vector :math:`S_i` of correctly classified instances.
    For some new instances with predicted class :math:`\\hat{y}`, SHE then
    uses the inner product :math:`f(x)^{\\top} S_{\\hat{y}}` as outlier score.

    :see Paper: `OpenReview <https://openreview.net/pdf?id=KkazG4lgKL>`__
    """

    requires_fit = True

    def __init__(self, backbone: Callable[[Tensor], Tensor], head: Callable[[Tensor], Tensor]):
        """
        :param backbone: feature extractor
        :param head: maps feature vectors to logits
        """
        super(SHE, self).__init__()
        self.backbone = backbone
        self.head = head
        self.patterns = None
        self.is_fitted = False

    def predict(self, x: Tensor) -> Tensor:
        """
        :param x:  model inputs
        """
        pass

    def predict_features(self, z: Tensor) -> Tensor:
        """
        :param z: features as given by the model
        """
        pass

    def fit(self: Self, data_loader: DataLoader) -> Self:
        """
        Extracts features and calculates mean patterns.

        :param data_loader: data to fit
        """
        pass

    @torch.no_grad()
    def _filter_correct_predictions(self, z: Tensor, y: Tensor, batch_size: int = 1024):
        """
        :param z: a tensor of shape (N, D) or similar
        :param y: labels of shape (N,)
        :param batch_size: how many samples we process at a time
        """
        pass

    def fit_features(self: Self, z: Tensor, y: Tensor, batch_size: int = 1024) -> Self:
        """
        Calculates mean patterns per class.

        :param z: features to fit
        :param y: labels
        :param batch_size: how many samples we process at a time
        """
        pass

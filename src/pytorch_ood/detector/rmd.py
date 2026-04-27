"""

.. image:: https://img.shields.io/badge/classification-yes-brightgreen?style=flat-square
   :alt: classification badge
.. image:: https://img.shields.io/badge/segmentation-no-red?style=flat-square
   :alt: classification badge

..  autoclass:: pytorch_ood.detector.RMD
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: predict_features
"""

import logging
import warnings
from typing import Callable, List, Optional, TypeVar

import torch
from torch import Tensor
from torch.autograd import Variable
from torch.utils.data import DataLoader

from pytorch_ood.detector.mahalanobis import Mahalanobis

from ..api import Detector, ModelNotSetException, RequiresFittingException
from ..utils import (
    TensorBuffer,
    contains_unknown,
    extract_features,
    is_known,
    is_unknown,
)

log = logging.getLogger(__name__)

Self = TypeVar("Self")


class RMD(Mahalanobis):
    """
    Implements the Relative Mahalanobis Distance (RMD) from the paper
    *A Simple Fix to Mahalanobis Distance for Improving Near-OOD Detection*.

    This method calculates a class center :math:`\\mu_y` for each class,
    and a shared covariance matrix :math:`\\Sigma` from the data.

    Additionally, it fits a background gaussian with mean :math:`\\mu_0` and covariance matrix
    :math:`\\Sigma_0` to all of the features and calculates outlier scores as

    .. math :: \\min_k \\lbrace d_k(f(x)) - d_0(f(x)) \\rbrace

    where :math:`d_k` is the mahalanobis score for class :math:`k` and :math:`d_0` is the
    mahalanobis score under the background gaussian.

    :see Paper: `ArXiv <https://arxiv.org/pdf/2106.09022.pdf>`__
    """

    def __init__(
        self,
        model: Optional[Callable[[Tensor], Tensor]],
    ):
        """
        :param model: the Neural Network, should output features. Can be ``None`` when
            using ``fit_features(...)`` and ``predict_features(...)`` directly.
        """
        super(RMD, self).__init__(model=model)

        self.background_mu = None
        self.background_cov = None
        self.background_precision = None

    def fit(self, data_loader: DataLoader) -> Self:
        """
        Fit parameters of the multi variate gaussian for the given loader.
        Ignores OOD Inputs.

        :param data_loader: data loader with training data
        """
        pass

    def fit_features(self: Self, z: Tensor, y: Tensor) -> Self:
        """
        Fit parameters of the multi variate gaussian. Ignores OOD inputs.

        :param z: features
        :param y: class labels
        :return:
        """
        pass

    def _background_score(self, z: Tensor) -> Tensor:
        pass

    def _class_score(self, z, k):
        pass

    def _calc_gaussian_scores(self, z: Tensor) -> Tensor:
        """
        This is written a bit differently compared to the mahalanobis paper
        """
        pass

    def predict_features(self, z: Tensor) -> Tensor:
        """
        Calculates mahalanobis distance directly on features.

        :param z: features, as given by the model.
        """
        pass

    def predict(self, x: Tensor) -> Tensor:
        """
        :param x: input tensor
        """
        pass

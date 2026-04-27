"""

.. image:: https://img.shields.io/badge/classification-yes-brightgreen?style=flat-square
   :alt: classification badge
.. image:: https://img.shields.io/badge/segmentation-no-red?style=flat-square
   :alt: segmentation badge
.. image:: https://img.shields.io/badge/AI_Coded-yes-blue?style=flat-square
   :alt: slop-badge

..  autoclass:: pytorch_ood.detector.GMM
    :members:
    :inherited-members:
    :show-inheritance:

"""

import logging
from typing import Callable, Optional, TypeVar

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from ..api import FeaturesDetector, ModelNotSetException, RequiresFittingException
from ..utils import contains_unknown, extract_features, is_known

log = logging.getLogger(__name__)
Self = TypeVar("Self")


class GMM(FeaturesDetector):
    """
    Implements a class-conditional Gaussian Mixture Model (GMM) for Out-of-Distribution Detection.

    Fits one Gaussian per class on penultimate-layer features, computing per-class means,
    covariance matrices, and mixing weights from the training data. The outlier score is the
    negative log-likelihood under the mixture:

    .. math::
        -\\log \\sum_{k=1}^{K} \\pi_k \\, \\mathcal{N}(z \\mid \\mu_k, \\Sigma_k)

    This extends :class:`Mahalanobis` by allowing **per-class covariance matrices** and
    using the full mixture likelihood (logsumexp) instead of the max over classes.
    """

    requires_fit = True

    def __init__(
        self,
        model: Optional[Callable[[Tensor], Tensor]],
        reg: float = 1e-6,
    ):
        """
        :param model: neural network to use for feature extraction (can be ``None`` for feature-based interface)
        :param reg: regularization added to the diagonal of each covariance matrix for numerical stability
        """
        self.model = model
        self.reg = reg
        # fitted parameters
        self._mu = None  # (K, D)
        self._precision = None  # (K, D, D)
        self._log_det = None  # (K,)
        self._log_weights = None  # (K,)

    def fit(self: Self, data_loader: DataLoader) -> Self:
        """
        Extract features and fit the GMM.

        :param data_loader: data loader with training data
        """
        pass

    def fit_features(self: Self, z: Tensor, labels: Tensor) -> Self:
        """
        Fit one Gaussian per class directly on features. OOD-labeled samples are ignored.

        :param z: features
        :param labels: class labels
        """
        pass

    def predict(self, x: Tensor) -> Tensor:
        """
        :param x: input tensor, will be passed through the model
        """
        pass

    def predict_features(self, z: Tensor) -> Tensor:
        """
        Calculate outlier scores from features using the negative GMM log-likelihood.

        :param z: features
        :return: outlier scores (higher = more OOD)
        """
        pass

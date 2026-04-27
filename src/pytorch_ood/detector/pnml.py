"""

.. image:: https://img.shields.io/badge/classification-yes-brightgreen?style=flat-square
   :alt: classification badge
.. image:: https://img.shields.io/badge/segmentation-no-red?style=flat-square
   :alt: segmentation badge
.. image:: https://img.shields.io/badge/AI_Coded-yes-blue?style=flat-square
   :alt: slop-badge

..  autoclass:: pytorch_ood.detector.PNML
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
from ..utils import extract_features, is_known

log = logging.getLogger(__name__)
Self = TypeVar("Self")


class PNML(FeaturesDetector):
    """
    Implements the pNML regret from
    *Single Layer Predictive Normalized Maximum Likelihood for Out-of-Distribution Detection*.

    Uses normalized penultimate-layer features together with the classifier probabilities
    to compute the pNML regret. Higher regret indicates a more likely OOD sample.

    For normalized training features :math:`X`, their Moore-Penrose pseudoinverse
    :math:`X^+`, normalized test feature :math:`z`, classifier probabilities
    :math:`p_i(z)`, and
    :math:`\\kappa(z) = \\frac{z^\\top X^+ X^{+\\top} z}{1 + z^\\top X^+ X^{+\\top} z}`,
    the detector scores a sample by

    .. math::
        R(z) = \\frac{1}{\\log C}
        \\log \\sum_{i=1}^{C}
        \\frac{p_i(z)}{p_i(z) + (1 - p_i(z)) p_i(z)^{\\kappa(z)}}.

    Intuitively, the score is low when a sample is well supported by the training feature geometry
    and the classifier is confident, and high when the sample falls in weakly supported directions.

    :see Paper:
        `ArXiv <https://arxiv.org/abs/2110.09246>`__
    :see Implementation:
        `GitHub <https://github.com/kobybibas/pnml_ood_detection>`__
    """

    requires_fit = True

    def __init__(
        self,
        backbone: Optional[Callable[[Tensor], Tensor]],
        head: Optional[Callable[[Tensor], Tensor]],
        eps: float = 1e-12,
    ):
        """
        :param backbone: neural network mapping inputs to penultimate-layer features
        :param head: classification head mapping normalized features to logits
        :param eps: numerical stability constant for probability clamping
        """
        self.backbone = backbone
        self.head = head
        self.eps = eps
        self._feature_projector = None
        self._log_num_classes = None

    def fit(self: Self, data_loader: DataLoader) -> Self:
        """
        Extract features and fit the pNML detector.

        :param data_loader: data loader with training data
        """
        pass

    def fit_features(self: Self, z: Tensor, labels: Tensor) -> Self:
        """
        Fit pNML directly on penultimate-layer features.

        Labels are only used to filter out OOD-marked samples when present.

        :param z: training features
        :param labels: class labels
        """
        pass

    def predict(self, x: Tensor) -> Tensor:
        """
        :param x: input tensor, will be passed through the backbone
        """
        pass

    def predict_features(self, z: Tensor) -> Tensor:
        """
        Calculate outlier scores using the normalized pNML regret.

        :param z: penultimate-layer features
        :return: outlier scores (higher = more OOD)
        """
        pass

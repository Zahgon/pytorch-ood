"""

.. image:: https://img.shields.io/badge/classification-yes-brightgreen?style=flat-square
   :alt: classification badge
.. image:: https://img.shields.io/badge/segmentation-no-red?style=flat-square
   :alt: segmentation badge
.. image:: https://img.shields.io/badge/AI_Coded-yes-blue?style=flat-square
   :alt: slop-badge

..  autoclass:: pytorch_ood.detector.fDBD
    :members:
    :inherited-members:
    :show-inheritance:

"""

import logging
from typing import TypeVar

import torch
from torch import Tensor
from torch.nn import Linear, Module
from torch.utils.data import DataLoader

from ..api import FeaturesDetector, ModelNotSetException, RequiresFittingException
from ..utils import extract_features

log = logging.getLogger(__name__)
Self = TypeVar("Self")


class fDBD(FeaturesDetector):
    """
    Implements the Fast Decision Boundary Distance detector from the paper
    *Fast Decision Boundary based Out-of-Distribution Detector*.

    Computes the closed-form distance from each sample's penultimate-layer features
    to the decision boundaries of the linear classification head, averaged over all
    non-predicted classes and normalized by the distance to the training feature mean.

    The score for a sample with features :math:`z` and predicted class :math:`\\hat{y}` is:

    .. math::
        - \\frac{1}{|C|-1} \\sum_{c \\neq \\hat{y}}
        \\frac{| \\text{logit}_{\\hat{y}} - \\text{logit}_c |}
        {\\lVert w_{\\hat{y}} - w_c \\rVert_2 \\cdot \\lVert z - \\mu \\rVert_2}

    where :math:`w_k` are the weight vectors of the classification head and :math:`\\mu`
    is the mean of training features. This method is hyperparameter-free.

    :see Paper: `ArXiv <https://arxiv.org/abs/2312.11536>`__
    :see Implementation: `GitHub <https://github.com/litianliu/fDBD-OOD>`__
    """

    requires_fit = True

    def __init__(self, encoder: Module, head: Linear) -> None:
        """
        :param encoder: model mapping inputs to penultimate-layer features
        :param head: the linear classification head of the model
        """
        super(fDBD, self).__init__()
        self.encoder = encoder
        self.head = head
        self.train_mean: Tensor = None
        self._denom_matrix: Tensor = None

    def _precompute_denom_matrix(self) -> None:
        """
        Precompute the pairwise weight-difference norms matrix.
        ``denom_matrix[p, c] = ||w_p - w_c||_2``, with diagonal set to 1 to avoid division by zero.
        """
        pass

    def fit(self: Self, data_loader: DataLoader) -> Self:
        """
        Compute the training feature mean :math:`\\mu`.

        :param data_loader: data loader with training data
        """
        pass

    def fit_features(self: Self, z: Tensor, *args, **kwargs) -> Self:
        """
        Compute the training feature mean directly from features.

        :param z: training features
        """
        pass

    def predict(self, x: Tensor) -> Tensor:
        """
        :param x: input tensor, will be passed through the encoder
        """
        pass

    @torch.no_grad()
    def predict_features(self, z: Tensor) -> Tensor:
        """
        Compute outlier scores from features.

        :param z: penultimate-layer features
        :return: outlier scores (higher = more OOD)
        """
        pass

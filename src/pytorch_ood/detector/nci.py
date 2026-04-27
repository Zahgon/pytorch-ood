"""

.. image:: https://img.shields.io/badge/classification-yes-brightgreen?style=flat-square
   :alt: classification badge
.. image:: https://img.shields.io/badge/segmentation-no-red?style=flat-square
   :alt: segmentation badge

..  autoclass:: pytorch_ood.detector.NCI
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members:
"""

from typing import TypeVar

import torch
from torch import Tensor
from torch.nn import Module, Linear

from ..api import FeaturesDetector, ModelNotSetException, RequiresFittingException
from ..utils import extract_features


Self = TypeVar("Self")


class NCI(FeaturesDetector):
    """
    Implements the Neural-Collapse Inspired OOD detector from the paper
    *Detecting Out-of-distribution through the Lens of Neural Collapse*.

    Computes a global mean :math:`\\mu_g` of all features from the fitting set to center representations during inference.
    Let :math:`h` be the representation of some input and :math:`z = h - \\mu_g` be the centered representation. The score is calculated as

    .. math::
        - \\frac{z \\cdot w_c}{\\lVert z \\rVert_2} - \\alpha \\lVert h \\rVert_1

    where :math:`w_c` is the weight vector for the class that the model predicted for the input, and :math:`\\alpha`
    is a hyper parameter that has to be determined manually.

    The first term will penalize inputs whose representation does not align with the class vectors,
    while the second term penalizes inputs whose representation resides close to the origin.

    :see Paper:
        `CVPR <https://arxiv.org/pdf/2311.01479>`__

    :see Implementation:
        `GitHub <https://github.com/litianliu/NCI-OOD>`__

    """

    requires_fit = True

    def __init__(self, encoder: Module, head: Linear, alpha: float = 0.0) -> None:
        """
        :param encoder: model mapping inputs to features
        :param head: the classification head of the model
        :param alpha: weight for feature norm penalty. Will be ignored if :math:`\\leq 0`
        """
        import copy

        super(NCI, self).__init__()
        self.encoder = encoder
        self.head = copy.deepcopy(head)
        self.alpha = alpha
        self.global_mean = None

    def fit(self: Self, data_loader) -> Self:
        """
        :param data_loader: data loader used to compute :math:`\\mu_g`
        """
        pass

    def fit_features(self: Self, z: torch.Tensor, *args, **kwargs) -> Self:
        """
        :param z: input features used to compute :math:`\\mu_g`
        """
        pass

    def predict(self, x: Tensor) -> Tensor:
        """
        Calculate outlier score for inputs, which will be passed through the encoder.

        :param x: input tensor, will be passed through model

        :return: outlier score
        """
        pass

    def _cos(self, centered_features: Tensor, class_weight_vectors: Tensor) -> Tensor:
        # dot product between class vectors and centered features
        pass

    @torch.no_grad()
    def predict_features(self, features: Tensor) -> Tensor:
        """
        Compute outlier scores based on features (without passing through encoder).

        :param features: features given by the model
        """
        pass

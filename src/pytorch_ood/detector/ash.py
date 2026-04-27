"""

.. image:: https://img.shields.io/badge/classification-yes-brightgreen?style=flat-square
   :alt: classification badge
.. image:: https://img.shields.io/badge/segmentation-yes-brightgreen?style=flat-square
   :alt: segmentation badge

..  autoclass:: pytorch_ood.detector.ASH
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: fit
"""

import logging
from typing import Callable, TypeVar

import numpy as np
import torch.nn
from torch import Tensor

from ..api import FeatureMapsDetector
from .energy import EnergyBased

log = logging.getLogger(__name__)
Self = TypeVar("Self")


def ash_b(x: Tensor, percentile: float = 0.65) -> Tensor:
    pass


def ash_p(x: Tensor, percentile: float = 0.65) -> Tensor:
    pass


def ash_s(x: Tensor, percentile: float = 0.65) -> Tensor:
    pass


class ASH(FeatureMapsDetector):
    """
    Implements ASH from the paper
    *Extremely Simple Activation Shaping for Out-of-Distribution Detection*.

    ASH prunes the activations in some layer of the network (backbone) by removing a certain percentile of
    the highest activations. The remaining activations are modified, depending on the particular variant selected, and
    propagated through the remainder (head) of the network.
    Then uses the energy based outlier score.
    This approach has been shown to increase OOD detection rates while maintaining ID accuracy.

    * ASH-P: only prune, do not modify
    * ASH-B: binarize remaining activations
    * ASH-S: rescale remaining activations

    The paper applies ASH after the last average pooling layer.

    Example Code:

    .. code :: python

        model = WideResNet()
        detector = ASH(
            backbone = model.features_before_pool,
            head = model.forward_from_before_pool,
            detector=EnergyBased.score
        )
        scores = detector(images)

    :see Paper: `ICLR 2023 <https://openreview.net/pdf?id=ndYXTEL6cZz>`__
    :see Website: `github.io <https://andrijazz.github.io/ash/>`__
    """

    variants = {
        "ash-s": ash_s,
        "ash-p": ash_p,
        "ash-b": ash_b,
    }

    def __init__(
        self,
        backbone: Callable[[Tensor], Tensor],
        head: Callable[[Tensor], Tensor],
        variant="ash-s",
        percentile: float = 0.65,
        detector: Callable[[Tensor], Tensor] = None,
    ):
        """
        :param variant: one of ``ash-p``, ``ash-b``, ``ash-s``
        :param backbone: first part of model to use, should output feature maps
        :param head: second part of model used after applying ash, should output logits
        :param percentile: amount of activations to modify
        :param detector: detector that maps model outputs to outlier scores. Default is Energy based.
        """
        assert variant in self.variants

        self.backbone = backbone
        self.head = head
        self.percentile = percentile
        self.ash: Callable[[Tensor, float], Tensor] = self.variants[variant]
        self.detector = detector or EnergyBased.score

    def predict(self, x: Tensor) -> Tensor:
        """
        :param x: input, will be passed through network
        """
        pass

    def predict_feature_maps(self, x: Tensor) -> Tensor:
        pass

"""
CACLoss
----------------------------------------------

..  automodule:: pytorch_ood.nn.loss.cac
    :members: cac_rejection_score, CACLoss

"""

import torch as torch
import torch.nn as nn

#
from torch.nn import functional as F

from ..model.centers import ClassCenters
from ..utils import is_known


class CACLoss(nn.Module):
    """
    Class Anchor Clustering Loss from the paper
    *Class Anchor Clustering: a Distance-based Loss for Training Open Set Classifiers*.

    They place a class conditional center (called anchor) in the output space of the model and pull representations of
    points of a class :math:`y` towards the corresponding center :math:`\\mu_y` during training.
    The centers are initialized as unit vectors scaled by a magnitude and not trainable.

    They also propose an outlier score based on the distance which is implemented in the :meth:`CACLoss.score` method.

    Example code is provided :doc:`here <auto_examples/loss/unsupervised/cac>`


    :see Paper: `WACV 2022 <https://arxiv.org/abs/2004.02434>`_
    :see Implementation: `GitHub <https://github.com/dimitymiller/cac-openset/>`_

    """

    def __init__(self, n_classes: int, magnitude: float = 1.0, alpha: float = 1.0):
        """
        Centers are initialized as unit vectors, scaled by the magnitude.

        :param n_classes: number of classes :math:`C`
        :param magnitude: magnitude of class anchors
        :param alpha: :math:`\\alpha` weight for anchor term
        """
        super(CACLoss, self).__init__()
        self.n_classes = n_classes
        self.magnitude = magnitude
        self.alpha = alpha
        # anchor points are fixed, so they do not require gradients
        self._centers = ClassCenters(n_classes, n_classes, fixed=True)
        self._init_centers()

    @property
    def centers(self) -> ClassCenters:
        """
        The class centers :math:`\\mu_y`.
        """
        pass

    def _init_centers(self) -> None:
        """Init anchors as unit vectors, scale by magnitude"""
        pass

    def forward(self, distances: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculates the CAC loss, based on the given distance matrix and target labels.
        OOD inputs will be ignored.

        :param distances:  matrix of distances of each point to each center with shape :math:`B \\times C`.
        :param target: labels for samples
        """
        pass

    def distance(self, x: torch.Tensor) -> torch.Tensor:
        """

        :param x: input points
        :return: matrix with squared distances from each point to each center with shape :math:`B \\times C`.
        """
        pass

    @staticmethod
    def score(distance: torch.Tensor) -> torch.Tensor:
        """
        Rejection score proposed in the paper.

        :param distance: distance of instances to class centers
        :return: outlier scores
        """
        pass

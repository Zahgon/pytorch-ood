import logging

import torch
import torch.nn as nn
from torch.nn.functional import softmin

from ..model.centers import RunningCenters
from ..utils import is_known, pairwise_distances

log = logging.getLogger(__name__)


def _get_center_distances(mu: torch.Tensor, eps: float = 1e24) -> torch.Tensor:
    """
    Get distances of centers

    :param mu: centers
    :param eps: very large values to for diagonal entries
    :return: distance matrix
    """
    pass


class IILoss(nn.Module):
    """
    II Loss function from *Learning a neural network based representation for open set recognition*.


    :see Paper: `ArXiv <https://arxiv.org/pdf/1802.04365.pdf>`__
    :see Implementation: `GitHub <https://github.com/shrtCKT/opennet>`__

    .. warning::
         * We added running centers for online class center estimation. This is only an approximation and results
           might be different if the centers are actually calculated as described in the paper.
           However, this enables better estimation of the performance during training, without having calculate
           the centers over the entire dataset. Empirically, we found that these centers work well.

    """

    def __init__(self, n_classes: int, n_embedding: int, alpha: float = 1.0):
        """
        :param n_classes: number of classes
        :param n_embedding: embedding dimensionality
        :param alpha: weight for both loss terms
        """
        super(IILoss, self).__init__()
        self.num_classes = n_classes
        self.running_centers = RunningCenters(n_classes=n_classes, n_embedding=n_embedding)
        self.alpha = alpha

    @property
    def centers(self) -> RunningCenters:
        """
        :return: current class center estimates
        """
        pass

    def _calculate_spreads(
        self, mu: torch.Tensor, x: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """
         Calculate sum of (squared) distances of all instances to the class center

        :param mu: centers
        :param x: embeddings
        :param targets: target labels
        :return: sum of squared distance to centers
        """
        pass

    def distance(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: embeddings
        :return: distances matrix with distances to class centers in output space
        """
        pass

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class membership probability

        :param x: embeddings
        :return: class membership probabilities
        """
        pass

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Updates running centers

        :param x: embeddings of samples
        :param target: label of samples
        """
        pass

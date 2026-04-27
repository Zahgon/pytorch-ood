import logging
from typing import TypeVar

import numpy as np
import scipy.spatial.distance as distance

from .libnotmr import LibNotMR

Self = TypeVar("Self")

log = logging.getLogger(__name__)


class OpenMax(object):
    """
    Implementation of the OpenMax Layer as proposed in *Towards Open Set Deep Networks*.

    The methods determines a center :math:`\\mu_y` for each class in the logits space of a model, and then
    creates a statistical model of the distances of correct classified inputs.
    It uses extreme value theory to detect outliers.

    :param tailsize: length of the tail to fit the distribution to
    :param alpha: number of class activations to revise
    :param euclid_weight: weight for the Euclidean distance.

    :see Paper: `ArXiv <https://arxiv.org/abs/1511.06233>`__
    :see Implementation: `GitHub <https://github.com/abhijitbendale/OSDN>`__
    """

    def __init__(self, tailsize=25, alpha=10, euclid_weight=1.0):
        self.tailsize = tailsize
        self.alpha = alpha
        self.euclid_weight = euclid_weight
        self.cos_weight = 1 - euclid_weight
        self.centers = None  # class centers, i.e. MAVs
        self.n_dims = None
        self.distributions = None  # weibull distributions
        self.is_fitted = None
        self._reset()

    def _reset(self):
        pass

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        """
        Fit Openmax layer

        :param x: class activations/logits for samples
        :param y: labels for samples
        """
        pass

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Calculate revised activation vector.

        :param x: class activations/logits for samples

        :returns: revised activation vector
        """
        pass

    def _get_center(self, x):
        pass

    def _get_dists_to_center(self, clazz, x):
        pass

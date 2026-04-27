"""
.. image:: https://img.shields.io/badge/classification-yes-brightgreen?style=flat-square
   :alt: classification badge
.. image:: https://img.shields.io/badge/segmentation-no-red?style=flat-square
   :alt: segmentation badge
.. image:: https://img.shields.io/badge/AI_Coded-yes-blue?style=flat-square
   :alt: slop-badge

..  autoclass:: pytorch_ood.detector.NACUE
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members:
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader

from pytorch_ood.api import Detector, ModelNotSetException, RequiresFittingException


def _default_feature_reduce(z: Tensor) -> Tensor:
    """
    Reduce a layer output `z` to a 2D tensor (B, N).
    - If z is already (B, N): leave as is.
    - If z is (B, C, H, W): average over spatial dims => (B, C)
    - Otherwise: flatten all but batch => (B, -1)
    """
    pass


def _bin_indices(z_hat: Tensor, m: int) -> Tensor:
    """
    Map z_hat in [0,1] to integer bins in {0,...,m-1}.
    """
    pass


def _bin_indices_logit(z_hat: torch.Tensor, m: int, U: float = 10.0) -> torch.Tensor:
    pass


def _bin_indices_geometric(z_hat: torch.Tensor, m: int, eps: float = 1e-6) -> torch.Tensor:
    # symmetric geometric bins on (0, 1): dense near 0 and 1
    pass


@dataclass
class _LayerStats:
    m: int
    o_star: int
    counts: Tensor  # (N, M) int64


class NACUE(Detector):
    """
    Neuron Activation Coverage from the paper *Neuron Activation Coverage: Rethinking Out-of-Distribution Detection and Generalization*

    :see Paper:
        `ICLR <https://arxiv.org/pdf/2306.02879>`__
    """

    requires_fit = True

    def __init__(
        self,
        model: Optional[Module],
        layers: Sequence[Module],
        m_bins: Union[int, Sequence[int]] = 50,
        alpha: Union[float, Sequence[float]] = 100.0,
        o_star: Union[int, Sequence[int]] = 50,
        feature_reduce: Callable[[Tensor], Tensor] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        """
        :param model: A classifier that returns logits of shape :math:`(B, C)`, where :math:`B` denotes the batch size and
                      :math:`C` the number of classes.
        :param layers: Sequence of modules whose outputs :math:`z` are used to compute NAC. For a ResNet-style architecture, e.g.
                      ``[model.layer1, model.layer2, model.layer3, model.layer4]``.
        :param m_bins: Number of histogram bins :math:`M`. Either a single value (shared across all layers) or one value per layer.
        :param alpha: Sigmoid steepness parameter :math:`\\alpha`. Either a single value (shared across all layers) or one value
                      per layer.
        :param o_star: Bin-filling parameter :math:`O^*` (minimum count required for full coverage). Either a single value
                       (shared across all layers) or one value per layer.
        :param feature_reduce: Function mapping a layer output tensor to a 2D tensor of shape :math:`(B, N)`, where :math:`B`
                              denotes the batch size and :math:`N` the number of neurons. Defaults to: identity for tensors of
                              shape :math:`(B, N)`, spatial mean for tensors of shape :math:`(B, C, H, W)`, otherwise flatten.
        :param device: Optional device used during fitting and prediction.
        """
        self.model = model
        self.layers = list(layers)
        self.feature_reduce = feature_reduce or _default_feature_reduce
        self._device = torch.device(device) if device is not None else None

        def _expand(v, cast):
            pass

        self.m_bins = _expand(m_bins, int)
        self.alpha = _expand(alpha, float)
        self.o_star = _expand(o_star, int)

        self._fitted: bool = False
        self._stats: List[_LayerStats] = []
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._captured: List[Tensor] = []

    # ----------------------------- pytorch-ood API -----------------------------

    def fit(self, data_loader: DataLoader) -> "NACUE":
        pass

    def predict(self, x: Tensor) -> Tensor:
        pass

    # ----------------------------- internals -----------------------------

    def _init_hooks(self) -> None:
        pass

    def _remove_hooks(self) -> None:
        pass

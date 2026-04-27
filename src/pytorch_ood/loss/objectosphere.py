import logging
from typing import Optional

import torch
from torch import Tensor, nn

from ..utils import (
    apply_reduction,
    contains_known,
    contains_unknown,
    is_known,
    is_unknown,
)
from . import EntropicOpenSetLoss

log = logging.getLogger(__name__)


class ObjectosphereLoss(nn.Module):
    """
    From the paper *Reducing Network Agnostophobia*.

    .. math::
       \\mathcal{L}(x, y) = \\mathcal{L}_E(x,y)  + \\alpha
       \\Biggl \\lbrace
       {
       \\max \\lbrace 0, \\xi - \\lVert F(x) \\rVert \\rbrace^2 \\quad \\text{if } y \\geq 0
        \\atop
       \\lVert F(x) \\rVert_2^2 \\hspace{3.7cm}  \\text{ otherwise }
       }

    where :math:`F(x)` are deep features in some layer of the model, and
    :math:`\\mathcal{L}_E` is the Entropic Open-Set Loss.


    :see Paper:
        `NeurIPS <https://proceedings.neurips.cc/paper/2018/file/48db71587df6c7c442e5b76cc723169a-Paper.pdf>`__

    """

    def __init__(self, alpha: float = 1.0, xi: float = 1.0, reduction: Optional[str] = "mean"):
        """

        :param alpha: weight coefficient
        :param xi: minimum feature magnitude :math:`\\xi`
        """
        super(ObjectosphereLoss, self).__init__()
        self.alpha = alpha
        self.xi = xi
        self.entropic = EntropicOpenSetLoss(reduction=None)
        self.reduction = reduction

    def forward(self, logits: Tensor, features: Tensor, target: Tensor) -> Tensor:
        """

        :param logits: class logits :math:`f(x)`
        :param features: deep features :math:`F(x)`
        :param target: target labels :math:`y`
        :return: the loss
        """
        pass

    @staticmethod
    def score(logits: Tensor) -> Tensor:
        """
        Outlier score used by the objectosphere loss.

        :param logits: instance logits
        :return: outlier scores
        """
        pass

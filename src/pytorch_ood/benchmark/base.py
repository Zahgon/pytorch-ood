import re
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union, overload

import torch
from torch.utils.data import DataLoader, Dataset

from pytorch_ood.api import Detector, FeaturesDetector, LogitsDetector
from pytorch_ood.detector.mahalanobis import Mahalanobis
from pytorch_ood.utils import OODMetrics, TensorBuffer

_CACHE_VERSION = 1


def _sanitize_cache_token(value: str) -> str:
    pass


class Benchmark(ABC):
    """
    Base class for Benchmarks
    """

    @abstractmethod
    def train_set(self) -> Dataset:
        """
        Training dataset
        """

    @abstractmethod
    def test_sets(self, known=True, unknown=True) -> List[Dataset]:
        """
        List of the different test datasets.
        If known and unknown are true, each dataset contains ID and OOD data.

        :param known: include ID
        :param unknown: include OOD
        """
        pass

    def _ensure_cache_state(self):
        pass

    def _warn_once(self, key: str, message: str) -> None:
        pass

    @staticmethod
    def _normalize_detectors(
        detector: Union[Detector, Sequence[Detector]],
    ) -> Tuple[List[Detector], bool]:
        pass

    @staticmethod
    def _get_logits_producer(detector: LogitsDetector):
        pass

    @staticmethod
    def _get_features_producer(detector: FeaturesDetector):
        pass

    @staticmethod
    def _producer_token(producer) -> str:
        pass

    def _memory_cache_key(
        self,
        split: str,
        dataset_name: str,
        representation: str,
        producer,
        cache_key: Optional[str],
    ) -> Tuple[str, str, str, int, Optional[str]]:
        pass

    def _cache_file_path(
        self,
        cache_dir: str,
        split: str,
        dataset_name: str,
        representation: str,
        producer,
        cache_key: str,
    ) -> Path:
        pass

    def _load_disk_cache(
        self,
        cache_dir: Optional[str],
        split: str,
        dataset_name: str,
        representation: str,
        producer,
        cache_key: Optional[str],
    ) -> Optional[Dict]:
        pass

    def _save_disk_cache(
        self,
        payload: Dict,
        cache_dir: Optional[str],
        split: str,
        dataset_name: str,
        representation: str,
        producer,
        cache_key: Optional[str],
    ) -> None:
        pass

    @staticmethod
    def _extract_representation(
        data_loader: DataLoader,
        producer,
        device: str,
        representation: str,
    ) -> Dict:
        pass

    def _get_representation_cache(
        self,
        split: str,
        dataset_name: str,
        representation: str,
        producer,
        data_loader: DataLoader,
        device: str,
        persist_memory: bool,
        cache_dir: Optional[str],
        cache_key: Optional[str],
        local_cache: Dict,
    ) -> Dict:
        pass

    @staticmethod
    def _supports_cached_logits(detector: Detector) -> bool:
        pass

    @staticmethod
    def _supports_cached_features(detector: Detector) -> bool:
        pass

    @staticmethod
    def _evaluate_raw(detector: Detector, data_loader: DataLoader, device: str) -> Dict:
        pass

    @staticmethod
    def _evaluate_logits(detector: LogitsDetector, payload: Dict) -> Dict:
        pass

    @staticmethod
    def _evaluate_features(detector: FeaturesDetector, payload: Dict) -> Dict:
        pass

    def _evaluate_single_detector(
        self,
        detector: Detector,
        dataset_name: str,
        data_loader: DataLoader,
        device: str,
        persist_memory: bool,
        cache_dir: Optional[str],
        cache_key: Optional[str],
        local_cache: Dict,
    ) -> Dict:
        pass

    @overload
    def evaluate(
        self,
        detector: Detector,
        loader_kwargs: Optional[Dict] = None,
        device: str = "cpu",
        cache: bool = False,
        cache_dir: Optional[str] = None,
        cache_key: Optional[str] = None,
    ) -> List[Dict]:
        ...

    @overload
    def evaluate(
        self,
        detector: Sequence[Detector],
        loader_kwargs: Optional[Dict] = None,
        device: str = "cpu",
        cache: bool = False,
        cache_dir: Optional[str] = None,
        cache_key: Optional[str] = None,
    ) -> List[Dict]:
        ...

    def evaluate(
        self,
        detector: Union[Detector, Sequence[Detector]],
        loader_kwargs: Optional[Dict] = None,
        device: str = "cpu",
        cache: bool = False,
        cache_dir: Optional[str] = None,
        cache_key: Optional[str] = None,
    ) -> List[Dict]:
        """
        Evaluate one detector or a list of detectors on all benchmark datasets.

        When several logits detectors or pooled-feature detectors are evaluated
        together, this method can reuse cached intermediate representations
        instead of recomputing model outputs for every detector. If ``cache=True``,
        those representations are also kept on the benchmark instance and reused
        across later ``evaluate(...)`` calls. If ``cache_dir`` is given, cached
        tensors are additionally persisted to disk.

        Disk-backed cache reuse is keyed only by user-provided ``cache_key`` and
        lightweight metadata, so cache correctness is the caller's responsibility.

        :param detector: detector instance or a sequence of detectors
        :param loader_kwargs: keyword arguments forwarded to the data loader
        :param device: device to move inputs and detectors to
        :param cache: keep cached representations on the benchmark instance
        :param cache_dir: optional directory for file-backed caches
        :param cache_key: user-supplied cache key used for disk cache reuse
        :return: benchmark results. For multiple detectors, each result includes
            a ``Detector`` field with the detector class name.
        """
        pass

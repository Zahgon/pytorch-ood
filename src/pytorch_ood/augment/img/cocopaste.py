from typing import Set, Callable, Union

import os
import random
from os.path import join

import numpy as np
from PIL import Image, ImageDraw
import torch
from collections import defaultdict
import json
from typing import List, Tuple

from torch import Tensor
from torchvision.datasets.utils import download_and_extract_archive


class InsertCOCO(Callable):
    """
    Transformation that inserts cropped COCO objects into images, marking the corresponding pixels of
    a segmentation mask as OOD.

    The inserted objects can be used as synthetic OOD objects for supervised training of OOD detectors.

    This was proposed in the paper  *Entropy Maximization and Meta Classification for
    Out-Of-Distribution Detection in Semantic Segmentation*.

    .. code :: python

        insert_coco = InsertCOCO(
            coco_dir="data/coco",
            exclude_classes=["train", "bicycle"],
            p=0.1
        )

        img, mask = insert_coco(img, mask)


    :see Paper:  `ArXiv <https://arxiv.org/abs/2012.06575>`__
    """

    _class_exclusion = {
        "bddAnomaly": ["train", "bicycle", "motorcycle"],
        "Streethazards": [
            "traffic light",
            "stop sign",
            "vase",
            "refrigerator",
            "sink",
            "toaster",
            "oven",
            "dining table",
            "chair",
            "tennis racket",
        ],
    }

    def __init__(
        self,
        coco_dir: str,
        p: float = 0.1,
        n: int = 1,
        exclude_classes: Union[List[str], str] = None,
        annotation_per_image: int = 1,
        ood_mask_value: int = -1,
        upscale: float = 1.4150357439499515,
        year: int = 2017,
        min_img_size: int = 480,
        download: bool = False,
    ):
        """

        :param coco_dir: Directory to store the coco dataset
        :param p: Probability of inserting an OOD object to the image
        :param n: Number of inserted OOD objects per image
        :param exclude_classes: List of classes that should not be used for the OOD generation. Can also be
            one of ``bddAnomaly`` or ``Streethazards``.
        :param annotation_per_image: Number of different annotation that are used for the ood object per coco image.
            (E.g. if there are 2 elephants on a COCO image, if this parameter is 1, only 1 elephant is inserted)
        :param ood_mask_value: Value of the OOD segmentation mask pixels
        :param upscale: Upscale factor for the OOD object
        :param year: Year of the coco dataset
        :param min_img_size: Minimum size of the used coco image
        :param download: Set ``True`` to automatically download the COCO dataset
        """
        assert n > 0
        assert 0 <= p <= 1
        assert year in [2017]

        if not exclude_classes:
            exclude_classes = []

        self.coco_dir = coco_dir
        # check if coco_dir exists
        if not os.path.exists(self.coco_dir):
            os.makedirs(self.coco_dir)
        if isinstance(exclude_classes, str):
            if exclude_classes not in self._class_exclusion:
                raise ValueError(f"Unknown dataset: {exclude_classes}")
            self.exclude_classes = self._class_exclusion[exclude_classes]
        else:
            self.exclude_classes = exclude_classes

        self.year = year
        self.upscale = upscale
        self.ood_rate = p
        self.ood_mask_value = ood_mask_value
        self.ood_per_image = n
        self.annotation_per_coco_image = annotation_per_image
        self.in_class_label = 0
        self.out_class_label = 254
        self.min_size_of_img = min_img_size
        # download 2017 trainset
        self.img_url = "http://images.cocodataset.org/zips/train2017.zip"
        self.images_dir = join(self.coco_dir, f"train{str(self.year)}")

        # http://images.cocodataset.org/annotations/annotations_trainval2017.zip
        self.annottations_url = (
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
        )
        self.annotation_dir = join(
            self.coco_dir, f"annotations/instances_train{str(self.year)}.json"
        )

        if download:
            self.download()

        self.tools = COCO(join(self.coco_dir, f"annotations/instances_train{str(self.year)}.json"))

        self.usable_image_ids = self._init_ids()

    # inspired from https://github.com/tla93/InpaintingOutlierSynthesis/blob/main/src/train_coco.py
    def __call__(self, img: Image.Image, target: Tensor) -> Tuple[Image.Image, Tensor]:
        """
        Check if OOD should be added and add it with the given probability

        :param img: input image
        :param target: segmentation mask for image
        :return: Tuple with image and target tensor with inserted object(s)
        """
        if random.random() <= self.ood_rate:
            target = Image.fromarray(np.array(target, dtype=np.uint8))
            img, target = self._add_ood(img, target)
            target = torch.tensor(target, dtype=torch.int64)

        return img, target

    def _add_ood(self, img: Image.Image, segm: Image.Image) -> Tuple[Image.Image, np.ndarray]:
        """
        Add OOD objects to the image and manipulate the segmentation in the same way

        :param img: image
        :param segm: segmentation
        :return: img, segm
        """
        pass

    def _random_pos_and_scale(self, orig_img_dim) -> tuple:
        """
        Load random coco image and scale it to a random size and rotate it by a random angle
        :param orig_img_dim: original image dimensions
        :return: rotated_ood_image, x_pixel, y_pixel
        """
        pass

    # Parts of this function is inspired from
    # https://github.com/robin-chan/meta-ood/blob/master/preparation/prepare_coco_segmentation.py
    def _load_coco_annotation_dynamic(self) -> np.ndarray:
        """
        Load a random coco image and return the snipped of the coco image with the ood object

        :return: snipped of the ood object
        """
        pass

    def _init_ids(self) -> list:
        """
        Determines all available ids of coco images that do not contain any of the excluded classes
        :return: list of usable image ids
        """
        pass

    def download(self) -> None:
        """
        Download the coco dataset if not already downloaded
        """
        pass


def _isArrayLike(obj):
    """
    Check if an object is array-like (list, tuple, or other iterable).

    :param obj: The object to check.
    :return: True if the object is array-like, False otherwise.
    """
    pass


def read_coco_annotations(annotations_file):
    """
    Load COCO annotations from a JSON file.

    :param annotations_file: Path to the COCO annotations JSON file.
    :return: Parsed COCO data. (dict)
    """
    pass


def rle_decode(rle, img_shape):
    """
    Decode RLE encoded mask into a binary mask.

    :param rle: Dictionary with 'counts' and 'size' for RLE encoding.
    :param img_shape: Tuple (height, width) of the image size.
    :return: Binary mask as a numpy array. (np.ndarray)
    """
    pass


def create_mask_from_segmentation(segmentation, image_size):
    """
    Create a binary mask from segmentation data, which can be either polygons or RLE.

    :param segmentation: List of polygons or RLE data representing the segmentation. (list of lists or dict)
    :param image_size: Size of the image as (width, height). (tuple of int)
    :return: Binary mask as a numpy array. (np.ndarray)
    """
    pass


def generate_masks(coco_data, image_id):
    """
    Generate masks for a specific image ID from COCO annotations.

    :param coco_data: Parsed COCO data. (dict)
    :param image_id: ID of the image to generate masks for. (int)
    :return: List of binary masks as numpy arrays. (list of np.ndarray)
    """
    pass


class COCO(object):
    """
    A simplified version of the COCO (Common Objects in Context) class,
    used for handling COCO dataset annotations without relying on the pycocotools library.
    """

    def __init__(self, annotation_file=None):
        """
        Initialize the COCO object, optionally loading annotations from a file.

        :param annotation_file: Path to the COCO annotation JSON file.
        """
        self.dataset, self.anns, self.cats, self.imgs = dict(), dict(), dict(), dict()
        self.imgToAnns, self.catToImgs = defaultdict(list), defaultdict(list)
        self.annotation_file = annotation_file
        if annotation_file is not None:
            # Load annotations from the provided file
            import json

            with open(annotation_file, "r") as f:
                self.dataset = json.load(f)
            self.createIndex()

    def createIndex(self):
        """
        Create indices for quick lookup of annotations, images, and categories.
        """
        pass

    def getAnnIds(self, imgIds=[], catIds=[], areaRng=[]):
        """
        Get annotation IDs that satisfy given filter conditions.

        :param imgIds: List of image IDs or a single image ID to filter. (int or list of int)
        :param catIds: List of category IDs or a single category ID to filter. (int or list of int)
        :param areaRng: Range of area sizes to filter annotations. (list of int)
        :return: List of annotation IDs that match the conditions. (list of int)
        """
        pass

    def getCatIds(self, catNms=[], supNms=[], catIds=[]):
        """
        Get category IDs that satisfy given filter conditions.

        :param catNms: List of category names to filter. (list of str)
        :param supNms: List of supercategory names to filter. (list of str)
        :param catIds: List of category IDs or a single category ID to filter. (int or list of int)
        :return: List of category IDs that match the conditions. (list of int)
        """
        pass

    def getImgIds(self, imgIds=[], catIds=[]):
        """
        Get image IDs that satisfy the given filter conditions.

        :param imgIds: List of image IDs or a single image ID to filter. (int or list of int)
        :param catIds: List of category IDs or a single category ID to filter. (int or list of int)
        :return: List of image IDs that match the conditions. (list of int)
        """
        pass

    def loadAnns(self, ids=List[int]):
        """
        Load annotations with the specified IDs.

        :param ids: List of annotation IDs or a single annotation ID to load. (int or list of int)
        :return: List of annotation dictionaries corresponding to the IDs. (list of dict)
        """
        pass

    def loadImgs(self, ids=List[int]):
        """
        Load images with the specified IDs.

        :param ids: List of image IDs or a single image ID to load. (int or list of int)
        :return: List of image dictionaries corresponding to the IDs. (list of dict)
        """
        pass

    def annToMask(self, ann, img_size):
        """
        Convert annotation data to a binary mask.

        :param ann: Annotation data. (dict)
        :param img_size: Size of the image as (width, height). (tuple of int)
        :return: Binary mask as a numpy array. (np.ndarray)
        """
        pass

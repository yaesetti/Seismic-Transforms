import numpy as np
from typing import Optional
from minerva.transforms import (
    _TransformsPipeline,
    CastToTransform,
    ExternalTransform,
    RandomGaussianBlurTransform,
    RandomCropTransform,
    RandomFlipTransform,
)


from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader


def to_binary_mask(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.float32)


class _SaltArrayTransform:
    """Adapt DeepRock's array callback to Minerva's dict transform API."""

    def __init__(self, key: str, transform: _TransformsPipeline):
        self.key = key
        self.transform = transform

    def __call__(self, array: np.ndarray) -> np.ndarray:
        # DeepRockDataset expands grayscale images to (C, H, W) before this
        # callback, while Minerva spatial transforms expect (H, W, C).
        channels_first = self.key == "image" and array.ndim == 3
        if channels_first:
            array = np.moveaxis(array, 0, -1)
        transformed = self.transform({self.key: array})[self.key]
        return np.moveaxis(transformed, -1, 0) if channels_first else transformed


def _salt_transforms(
    key: str, augmentation: str = "", seed: Optional[int] = None
) -> _TransformsPipeline:
    steps = []
    if key == "label":
        steps.append(ExternalTransform([key], to_binary_mask))
    steps.append(CastToTransform([key], "float32" if key == "image" else "int64"))
    if augmentation == "hflip":
        steps.append(RandomFlipTransform([key], possible_axis=1, prob=0.5, seed=seed))
    elif augmentation == "vflip":
        steps.append(RandomFlipTransform([key], possible_axis=0, prob=0.5, seed=seed))
    elif augmentation == "hflip+vflip":
        steps.extend([
            RandomFlipTransform([key], possible_axis=1, prob=0.5, seed=seed),
            RandomFlipTransform(
                [key],
                possible_axis=0,
                prob=0.5,
                seed=None if seed is None else seed + 1,
            ),
        ])
    elif augmentation == "crop":
        steps.append(RandomCropTransform([key], crop_size=(112, 112), pad_mode="reflect", seed=seed))
    elif augmentation == "gblur" and key == "image":
        steps.append(RandomGaussianBlurTransform([key], kernel_size=5, prob=0.5, seed=seed))
    return _TransformsPipeline(steps)


def _salt_image_transforms(
    augmentation: str = "", seed: Optional[int] = None
) -> _SaltArrayTransform:
    return _SaltArrayTransform(
        "image", _salt_transforms("image", augmentation, seed)
    )


def _salt_label_transforms(
    augmentation: str = "", seed: Optional[int] = None
) -> _SaltArrayTransform:
    return _SaltArrayTransform(
        "label", _salt_transforms("label", augmentation, seed)
    )


class SaltDataModule(DeepRockDataModule):
    task = "salt"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Transform objects in AVAILABLE_DATASETS are class-level templates.
        # Build per-instance transforms so each experiment's seed controls its
        # augmentation stream without mutating shared configurations.
        self.AVAILABLE_DATASETS = {
            name: {
                **config,
                "data_transforms": _salt_image_transforms(
                    name.partition("+")[2], seed=self.seed
                ),
                "label_transforms": _salt_label_transforms(
                    name.partition("+")[2], seed=self.seed
                ),
            }
            for name, config in type(self).AVAILABLE_DATASETS.items()
        }

    # DeepRockDataset currently invokes the image and label transforms
    # separately. Identical seeds keep their spatial random draws aligned.
    # Keep these pipelines in lockstep if their transform order changes.
    @staticmethod
    def _transforms(
        key: str, augmentation: str = "", seed: Optional[int] = None
    ) -> _TransformsPipeline:
        return _salt_transforms(key, augmentation, seed)

    @classmethod
    def _image_transforms(
        cls, augmentation: str = "", seed: Optional[int] = None
    ) -> _SaltArrayTransform:
        return _SaltArrayTransform(
            "image", cls._transforms("image", augmentation, seed)
        )

    @classmethod
    def _label_transforms(
        cls, augmentation: str = "", seed: Optional[int] = None
    ) -> _SaltArrayTransform:
        return _SaltArrayTransform(
            "label", cls._transforms("label", augmentation, seed)
        )

    AVAILABLE_DATASETS = {
        "tgs": {
            "partition": "partition_method_random",
            "readers": {
                "train": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "test": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "val": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
            },
            "data_transforms": _salt_image_transforms(),
            "label_transforms": _salt_label_transforms(),
            "out_channels": 1,
        },

        "tgs+hflip": {
            "partition": "partition_method_random",
            "readers": {
                "train": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "test": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "val": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
            },
            "data_transforms": _salt_image_transforms("hflip"),
            "label_transforms": _salt_label_transforms("hflip"),
            "out_channels": 1,
        },

        "tgs+vflip": {
            "partition": "partition_method_random",
            "readers": {
                "train": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "test": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "val": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
            },
            "data_transforms": _salt_image_transforms("vflip"),
            "label_transforms": _salt_label_transforms("vflip"),
            "out_channels": 1,
        },

        "tgs+hflip+vflip": {
            "partition": "partition_method_random",
            "readers": {
                "train": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "test": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "val": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
            },
            "data_transforms": _salt_image_transforms("hflip+vflip"),
            "label_transforms": _salt_label_transforms("hflip+vflip"),
            "out_channels": 1,
        },

        "tgs+crop": {
            "partition": "partition_method_random",
            "readers": {
                "train": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "test": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "val": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
            },
            "data_transforms": _salt_image_transforms("crop"),
            "label_transforms": _salt_label_transforms("crop"),
            "out_channels": 1,
        },

        "tgs+gblur": {
            "partition": "partition_method_random",
            "readers": {
                "train": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "test": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "val": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
            },
            "data_transforms": _salt_image_transforms("gblur"),
            "label_transforms": _salt_label_transforms("gblur"),
            "out_channels": 1,
        }
    }

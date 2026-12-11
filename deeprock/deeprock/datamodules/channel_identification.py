import numpy as np
from minerva.transforms.transform import CastTo, TransformPipeline
from minerva.transforms.random_transform import RandomFlip, RandomCrop
from seismic.transforms_temp import RandomGaussianBlur


from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader


def to_binary_mask(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.float32)


class ChannelIdentificationDataModule(DeepRockDataModule):
    task = "channel_identification"
    AVAILABLE_DATASETS = {
        "cigChannel": {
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
            "data_transforms": TransformPipeline([CastTo("float32")]),
            "label_transforms": TransformPipeline([CastTo("int64")]),
            "out_channels": 1,
        }
    }


class BinaryChannelIdentificationDataModule(DeepRockDataModule):
    task = "channel_identification"

    shared_hflip = RandomFlip(num_samples=2, possible_axis=-1, prob=0.5)
    shared_vflip = RandomFlip(num_samples=2, possible_axis=-2, prob=0.5)

    shared_crop = RandomCrop(crop_size=(256, 256), num_samples=2, pad_mode="reflect")

    # Gaussian Blur following Marcos' Paper
    shared_gblur = RandomGaussianBlur(
        num_samples=1,
        kernel_size=7,
        sigma_range=(0.1, 1.5),
        prob=0.5,
        channel_axis=0,
    )

    AVAILABLE_DATASETS = {
        "cigChannel": {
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
            "data_transforms": TransformPipeline([CastTo("float32")]),
            "label_transforms": TransformPipeline([to_binary_mask, CastTo("int64")]),
            "out_channels": 1,
        },

        "cigChannel+hflip": {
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
            "data_transforms": TransformPipeline([
                CastTo("float32"),
                shared_hflip
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_hflip
            ]),
            "out_channels": 1,
        },

        "cigChannel+vflip": {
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
            "data_transforms": TransformPipeline([
                CastTo("float32"),
                shared_vflip
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_vflip
            ]),
            "out_channels": 1,
        },

        "cigChannel+hflip+vflip": {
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
            "data_transforms": TransformPipeline([
                CastTo("float32"),
                shared_hflip,
                shared_vflip
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_hflip,
                shared_vflip
            ]),
            "out_channels": 1,
        },

        "cigChannel+crop": {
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
            "data_transforms": TransformPipeline([
                CastTo("float32"),
                shared_crop
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_crop
            ]),
            "out_channels": 1,
        },

        "cigChannel+gblur": {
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
            "data_transforms": TransformPipeline([
                CastTo("float32"),
                shared_gblur
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
            ]),
            "out_channels": 1,
        }
    }

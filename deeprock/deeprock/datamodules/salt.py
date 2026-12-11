import numpy as np
from minerva.transforms.transform import CastTo, TransformPipeline
from minerva.transforms.random_transform import RandomFlip, RandomCrop
from seismic.transforms_temp import RandomGaussianBlur, RandomVerticalPatchSwap, RandomShift, RandomAmplitudeScaling


from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader


def to_binary_mask(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.float32)


class SaltDataModule(DeepRockDataModule):
    task = "salt"

    shared_hflip = RandomFlip(num_samples=2, possible_axis=-1, prob=0.5)
    shared_vflip = RandomFlip(num_samples=2, possible_axis=0, prob=0.5)
    shared_crop = RandomCrop(crop_size=(112, 112), num_samples=2, pad_mode="reflect")
    # Gaussian Blur following Marcos' Paper
    shared_gblur = RandomGaussianBlur(
        num_samples=1,
        kernel_size=7,
        sigma_range=(0.1, 1.5),
        prob=0.5,
        channel_axis=0,
    )
    shared_vps = RandomVerticalPatchSwap(
        num_samples=2,
        patch_fraction=0.2,
        prob=0.5,
        channel_axis=0,
    )
    shared_hshift = RandomShift(
        num_samples=2,
        max_shift_fraction_horizontal=0.023,
        max_shift_fraction_vertical=0,
        prob=1,
    )
    shared_vshift = RandomShift(
        num_samples=2,
        max_shift_fraction_horizontal=0,
        max_shift_fraction_vertical=0.023,
        prob=1,
    )
    shared_hshift_vshift = RandomShift(
        num_samples=2,
        max_shift_fraction_horizontal=0.023,
        max_shift_fraction_vertical=0.023,
        prob=1,
    )
    shared_amp = RandomAmplitudeScaling(
        num_samples=1,
        scale_range=(0.7, 1.3),
        prob=0.5,
    )
    shared_test_hshift = RandomShift(
        num_samples=2,
        max_shift_fraction_horizontal=1,
        max_shift_fraction_vertical=0,
        prob=1,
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
            "data_transforms": TransformPipeline([CastTo("float32")]),
            "label_transforms": TransformPipeline([to_binary_mask, CastTo("int64")]),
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
            "data_transforms": TransformPipeline([
                CastTo("float32"),
                shared_gblur,
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
            ]),
            "out_channels": 1,
        },

        "tgs+vps": {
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
                shared_vps,
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_vps,
            ]),
            "out_channels": 1,
        },

        "tgs+amp": {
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
                shared_amp,
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
            ]),
            "out_channels": 1,
        },

        "tgs+hshift": {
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
                shared_hshift,
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_hshift,
            ]),
            "out_channels": 1,
        },

        "tgs+vshift": {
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
                shared_vshift,
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_vshift,
            ]),
            "out_channels": 1,
        },

        "tgs+hshift+vshift": {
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
                shared_hshift_vshift,
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_hshift_vshift,
            ]),
            "out_channels": 1,
        },

        "tgs+vshift": {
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
                shared_vshift,
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_vshift,
            ]),
            "out_channels": 1,
        },

        "tgs+test_hshift": {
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
                shared_test_hshift,
            ]),
            "label_transforms": TransformPipeline([
                to_binary_mask,
                CastTo("int64"),
                shared_test_hshift,
            ]),
            "out_channels": 1,
        },
    }

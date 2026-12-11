from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

from minerva.transforms.transform import Identity, _Transform
from minerva.transforms.random_transform import _RandomSyncedTransform


class GaussianBlur(_Transform):
    """Apply a Gaussian blur with a fixed kernel size and sigma."""

    def __init__(
        self,
        kernel_size: int = 5,
        sigma: float = 1.0,
        channel_axis: int = -1,
    ):
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be finite and non-negative")
        self.kernel_size = kernel_size
        self.sigma = float(sigma)
        self.channel_axis = channel_axis

    def _blur_plane(self, plane: np.ndarray) -> np.ndarray:
        dtype = plane.dtype
        if dtype == np.bool_:
            work = plane.astype(np.uint8)
        elif dtype in (np.int64, np.uint64):
            work = plane.astype(np.float64)
        elif dtype == np.float16:
            work = plane.astype(np.float32)
        else:
            work = plane

        blurred = cv2.GaussianBlur(
            work,
            (self.kernel_size, self.kernel_size),
            self.sigma,
        )
        if dtype == np.bool_:
            return blurred > 0
        if np.issubdtype(dtype, np.integer):
            limits = np.iinfo(dtype)
            blurred = np.clip(np.rint(blurred), limits.min, limits.max)
        return blurred.astype(dtype, copy=False)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 2:
            return self._blur_plane(x)
        if x.ndim == 3:
            channels_last = np.moveaxis(x, self.channel_axis, -1)
            blurred = np.stack(
                [
                    self._blur_plane(channels_last[..., channel])
                    for channel in range(channels_last.shape[-1])
                ],
                axis=-1,
            )
            return np.moveaxis(blurred, -1, self.channel_axis)
        raise ValueError(
            f"Expected a 2D array or channels-last 3D array, got shape {x.shape}"
        )

    def __str__(self) -> str:
        return (
            f"GaussianBlur(kernel_size={self.kernel_size}, sigma={self.sigma}, "
            f"channel_axis={self.channel_axis})"
        )


class RandomGaussianBlur(_RandomSyncedTransform):
    """Optionally blur an array, sampling sigma uniformly from a range.

    ``num_samples`` lets the old synchronized-transform pipeline use one
    sampled blur decision and sigma for a corresponding group of samples.
    For segmentation data, apply this transform to the image only; blurring a
    categorical mask would corrupt its class labels.
    """

    def __init__(
        self,
        num_samples: int = 1,
        kernel_size: int = 5,
        sigma_range: Tuple[float, float] = (0.1, 2.0),
        prob: float = 0.5,
        channel_axis: int = -1,
        seed: Optional[int] = None,
    ):
        super().__init__(num_samples, seed)
        low, high = sigma_range
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if not np.isfinite(low) or not np.isfinite(high) or low < 0 or low > high:
            raise ValueError("sigma_range must be finite, non-negative, and ordered")
        if not 0.0 <= prob <= 1.0:
            raise ValueError("prob must be between 0 and 1")
        self.kernel_size = kernel_size
        self.sigma_range = sigma_range
        self.prob = prob
        self.channel_axis = channel_axis

    def select_transform(self):
        """Choose a blur transform or identity using the synchronized RNG."""
        if self.rng.choice([True, False], p=[self.prob, 1.0 - self.prob]):
            sigma = self.rng.uniform(*self.sigma_range)
            return GaussianBlur(self.kernel_size, sigma, self.channel_axis)
        return Identity()

    def __str__(self) -> str:
        return (
            f"RandomGaussianBlur(num_samples={self.num_samples}, "
            f"kernel_size={self.kernel_size}, sigma_range={self.sigma_range}, "
            f"prob={self.prob}, channel_axis={self.channel_axis})"
        )


class _AmplitudeScale(_Transform):
    """Apply one fixed amplitude scale to an array or tensor."""

    def __init__(self, scale: float):
        self.scale = scale

    def __call__(self, x):
        return x * self.scale

    def __str__(self) -> str:
        return f"AmplitudeScale(scale={self.scale})"


class RandomAmplitudeScaling(_RandomSyncedTransform):
    """Randomly multiply seismic data by a sampled amplitude scale.

    Apply this to the data/image pipeline only, not to categorical labels.
    ``num_samples`` can be increased to share one sampled decision and scale
    across a synchronized group of data arrays.
    """

    def __init__(
        self,
        num_samples: int = 1,
        scale_range: Tuple[float, float] = (0.7, 1.3),
        prob: float = 0.5,
        seed: Optional[int] = None,
    ):
        super().__init__(num_samples, seed)
        if len(scale_range) != 2:
            raise ValueError("scale_range must contain exactly two values")
        low, high = scale_range
        if not np.isfinite(low) or not np.isfinite(high) or low < 0 or low > high:
            raise ValueError(
                "scale_range must be finite, non-negative, and ordered"
            )
        if not 0.0 <= prob <= 1.0:
            raise ValueError("prob must be between 0 and 1")
        self.scale_range = (float(low), float(high))
        self.prob = float(prob)

    def select_transform(self):
        if self.rng.random() < self.prob:
            scale = float(self.rng.uniform(*self.scale_range))
            return _AmplitudeScale(scale)
        return Identity()

    def __str__(self) -> str:
        return (
            f"RandomAmplitudeScaling(num_samples={self.num_samples}, "
            f"scale_range={self.scale_range}, prob={self.prob})"
        )

def _vertical_height_axis(x: np.ndarray, channel_axis: int) -> int:
    """Return the height axis for a 2D image or 3D image with channels."""
    if x.ndim == 2:
        return 0
    if x.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D array, got shape {x.shape}")
    channel_axis %= x.ndim
    return next(axis for axis in range(x.ndim) if axis != channel_axis)


def _spatial_shape(x: np.ndarray, channel_axis: int) -> Tuple[int, int]:
    if x.ndim == 2:
        return x.shape[0], x.shape[1]
    if x.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D array, got shape {x.shape}")
    channel_axis %= x.ndim
    axes = [axis for axis in range(x.ndim) if axis != channel_axis]
    return x.shape[axes[0]], x.shape[axes[1]]


def _swap_vertical_patches(
    x: np.ndarray,
    patch_fraction: float,
    permutation: Sequence[int],
    channel_axis: int,
) -> np.ndarray:
    height_axis = _vertical_height_axis(x, channel_axis)
    height = x.shape[height_axis]
    if height == 0:
        raise ValueError("Cannot swap patches in an array with zero height")

    patches = min(height, max(1, round(1.0 / patch_fraction)))
    order = tuple(permutation)
    if len(order) != patches or sorted(order) != list(range(patches)):
        raise ValueError(
            f"permutation must contain each index from 0 to {patches - 1} once"
        )

    height_first = np.moveaxis(x, height_axis, 0)
    bands = np.array_split(height_first, patches, axis=0)
    swapped = np.concatenate([bands[index] for index in order], axis=0)
    return np.moveaxis(swapped, 0, height_axis)


class VerticalPatchSwap(_Transform):
    """Reorder vertical bands using an explicit permutation.

    ``permutation`` gives the source band indices in output order. Arrays may
    be 2D, channels-last 3D, or channels-first 3D; set ``channel_axis`` for
    3D input. ``patch_fraction`` is the approximate fraction of image height
    per band. The number of bands is rounded from its reciprocal and the
    image height is split as evenly as possible.
    """

    def __init__(
        self,
        permutation: Sequence[int],
        patch_fraction: float = 0.1,
        channel_axis: int = -1,
    ):
        if not 0.0 < patch_fraction <= 1.0:
            raise ValueError("patch_fraction must be greater than 0 and at most 1")
        if any(not isinstance(index, (int, np.integer)) for index in permutation):
            raise TypeError("permutation entries must be integers")
        self.permutation = tuple(int(index) for index in permutation)
        self.patch_fraction = float(patch_fraction)
        self.channel_axis = channel_axis

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return _swap_vertical_patches(
            x, self.patch_fraction, self.permutation, self.channel_axis
        )

    def __str__(self) -> str:
        return (
            f"VerticalPatchSwap(permutation={self.permutation}, "
            f"patch_fraction={self.patch_fraction}, channel_axis={self.channel_axis})"
        )


class _SampledVerticalPatchSwap(_Transform):
    """Draw a permutation from the first sample and reuse it for the group."""

    def __init__(
        self,
        patch_fraction: float,
        channel_axis: int,
        rng: np.random.Generator,
    ):
        self.patch_fraction = patch_fraction
        self.channel_axis = channel_axis
        self.rng = rng
        self.permutation = None
        self.spatial_shape = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        spatial_shape = _spatial_shape(x, self.channel_axis)
        if self.spatial_shape is None:
            self.spatial_shape = spatial_shape
        elif spatial_shape != self.spatial_shape:
            raise ValueError(
                "Synchronized samples must have matching spatial dimensions; "
                f"expected {self.spatial_shape}, got {spatial_shape}"
            )
        height_axis = _vertical_height_axis(x, self.channel_axis)
        height = x.shape[height_axis]
        if height == 0:
            raise ValueError("Cannot swap patches in an array with zero height")
        num_patches = min(height, max(1, round(1.0 / self.patch_fraction)))
        if self.permutation is None:
            self.permutation = tuple(self.rng.permutation(num_patches).tolist())
        return VerticalPatchSwap(
            self.permutation,
            patch_fraction=self.patch_fraction,
            channel_axis=self.channel_axis,
        )(x)


class RandomVerticalPatchSwap(_RandomSyncedTransform):
    """Randomly reorder vertical bands, sharing one order across samples.

    Set ``num_samples`` to the number of related arrays to transform with the
    same sampled permutation (for example, 2 for an image and mask pair).
    """

    def __init__(
        self,
        num_samples: int = 1,
        patch_fraction: float = 0.1,
        prob: float = 1.0,
        channel_axis: int = -1,
        seed: Optional[int] = None,
    ):
        super().__init__(num_samples, seed)
        if not 0.0 < patch_fraction <= 1.0:
            raise ValueError("patch_fraction must be greater than 0 and at most 1")
        if not 0.0 <= prob <= 1.0:
            raise ValueError("prob must be between 0 and 1")
        self.patch_fraction = float(patch_fraction)
        self.prob = prob
        self.channel_axis = channel_axis

    def select_transform(self):
        if self.rng.random() < self.prob:
            return _SampledVerticalPatchSwap(
                self.patch_fraction,
                self.channel_axis,
                self.rng,
            )
        return Identity()

    def __str__(self) -> str:
        return (
            f"RandomVerticalPatchSwap(num_samples={self.num_samples}, "
            f"patch_fraction={self.patch_fraction}, prob={self.prob}, "
            f"channel_axis={self.channel_axis})"
        )

# Lateral Shift (Alonso)
ArrayLike = Union[np.ndarray, torch.Tensor]

class _SampledShift(_Transform):
    """Reuse one sampled spatial offset across an image/label pair."""

    def __init__(
        self,
        max_shift_fraction_horizontal: float,
        max_shift_fraction_vertical: float,
        rng: np.random.Generator,
        channel_axis: int,
    ):
        self.max_shift_fraction_horizontal = max_shift_fraction_horizontal
        self.max_shift_fraction_vertical = max_shift_fraction_vertical
        self.rng = rng
        self.channel_axis = channel_axis
        self.offset = None
        self.call_index = 0
        self.spatial_shape = None

    def __call__(self, array: ArrayLike) -> ArrayLike:
        if array.ndim not in (2, 3):
            raise ValueError(f"Expected a 2D or 3D array, got shape {array.shape}")
        spatial_shape = _spatial_shape(array, self.channel_axis)
        if self.spatial_shape is None:
            self.spatial_shape = spatial_shape
        elif spatial_shape != self.spatial_shape:
            raise ValueError(
                "Paired image and label must have matching spatial dimensions; "
                f"expected {self.spatial_shape}, got {spatial_shape}"
            )
        if self.offset is None:
            height, width = spatial_shape
            max_horizontal = round(self.max_shift_fraction_horizontal * width)
            max_vertical = round(self.max_shift_fraction_vertical * height)
            self.offset = (
                self.rng.integers(
                    -max_horizontal,
                    max_horizontal + 1,
                ),
                self.rng.integers(
                    -max_vertical,
                    max_vertical + 1,
                ),
            )

        # The shared transform is called first by the data pipeline, then by
        # the label pipeline in plot_transform_grid / paired sample pipelines.
        fill_value = 0 if self.call_index == 0 else RandomShift.IGNORE_LABEL
        self.call_index += 1
        return RandomShift._translate(
            array,
            *self.offset,
            fill_value=fill_value,
            channel_axis=self.channel_axis,
        )


class RandomShift(_RandomSyncedTransform):
    """Randomly shift paired image and label arrays by the same spatial offset.

    Pass one instance (normally with ``num_samples=2``) to both the image and
    label pipelines. The image pipeline must call it first, followed by the
    label pipeline. One offset is sampled per pair; values do not wrap at the
    boundaries. Exposed image pixels are filled with zero and exposed label
    pixels with ``IGNORE_LABEL``.

    Parameters
    ----------
    num_samples : int, default=2
        Number of paired inputs sharing an offset. Must be 2 (image and label).
    max_shift_fraction_horizontal : float, default=0.03
        Maximum horizontal shift as a fraction of image width, from 0 to 1.
        The fraction is converted to pixels by rounding ``fraction * width``.
    max_shift_fraction_vertical : float, default=0.0
        Maximum vertical shift as a fraction of image height, from 0 to 1.
        The fraction is converted to pixels by rounding ``fraction * height``.
    prob : float, default=0.5
        Probability of applying the shift to a paired image and label.
    channel_axis : int, default=0
        Channel dimension for 3D inputs. DeepRock uses channel-first images,
        so the default is appropriate there. Two-dimensional labels ignore it.
    seed : Optional[int], default=None
        Seed for reproducible offset sampling.

    The exposed label area uses the seismic dataset's ignore value ``-1``.

    Input
    -----
    A 2D or 3D NumPy array or PyTorch tensor on each call, first the image and
    then the corresponding label. Three-dimensional arrays are shifted by the
    same offset in every channel. Image and label spatial dimensions must
    match.
    """

    IGNORE_LABEL = -1

    def __init__(
        self,
        num_samples: int = 2,
        max_shift_fraction_horizontal: float = 0.03,
        max_shift_fraction_vertical: float = 0.0,
        prob: float = 0.5,
        seed: Optional[int] = None,
        channel_axis: int = 0,
    ):
        if num_samples != 2:
            raise ValueError(
                "RandomShift requires num_samples=2 (image and label)"
            )
        super().__init__(num_samples, seed)
        for name, value in (
            ("max_shift_fraction_horizontal", max_shift_fraction_horizontal),
            ("max_shift_fraction_vertical", max_shift_fraction_vertical),
        ):
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if not 0.0 <= prob <= 1.0:
            raise ValueError("prob must be between 0 and 1")
        self.max_shift_fraction_horizontal = float(max_shift_fraction_horizontal)
        self.max_shift_fraction_vertical = float(max_shift_fraction_vertical)
        self.prob = float(prob)
        self.channel_axis = channel_axis

    def select_transform(self):
        if self.rng.random() < self.prob:
            return _SampledShift(
                self.max_shift_fraction_horizontal,
                self.max_shift_fraction_vertical,
                self.rng,
                self.channel_axis,
            )
        return Identity()

    def __str__(self) -> str:
        return (
            f"RandomShift(num_samples={self.num_samples}, "
            f"max_shift_fraction_horizontal={self.max_shift_fraction_horizontal}, "
            f"max_shift_fraction_vertical={self.max_shift_fraction_vertical}, "
            f"prob={self.prob}, channel_axis={self.channel_axis})"
        )

    @staticmethod
    def _translate(
        array: ArrayLike,
        shift_horizontal: int,
        shift_vertical: int,
        fill_value: int,
        channel_axis: int = 0,
    ) -> ArrayLike:
        if array.ndim == 3:
            normalized_channel_axis = channel_axis % array.ndim
            if isinstance(array, torch.Tensor):
                channels_first = torch.movedim(array, normalized_channel_axis, 0)
                shifted = torch.stack(
                    [
                        RandomShift._translate(
                            channel,
                            shift_horizontal,
                            shift_vertical,
                            fill_value,
                        )
                        for channel in channels_first
                    ],
                    dim=0,
                )
                return torch.movedim(shifted, 0, normalized_channel_axis)
            channels_first = np.moveaxis(array, normalized_channel_axis, 0)
            shifted = np.stack(
                [
                    RandomShift._translate(
                        channel,
                        shift_horizontal,
                        shift_vertical,
                        fill_value,
                    )
                    for channel in channels_first
                ],
                axis=0,
            )
            return np.moveaxis(shifted, 0, normalized_channel_axis)
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D or 3D array, got shape {array.shape}")
        output = (
            torch.full_like(array, fill_value=fill_value)
            if isinstance(array, torch.Tensor)
            else np.full_like(array, fill_value=fill_value)
        )
        height, width = array.shape
        src_h0 = max(0, -shift_vertical)
        src_h1 = min(height, height - shift_vertical)
        dst_h0 = max(0, shift_vertical)
        dst_h1 = min(height, height + shift_vertical)
        src_w0 = max(0, -shift_horizontal)
        src_w1 = min(width, width - shift_horizontal)
        dst_w0 = max(0, shift_horizontal)
        dst_w1 = min(width, width + shift_horizontal)

        if src_h1 > src_h0 and src_w1 > src_w0:
            output[dst_h0:dst_h1, dst_w0:dst_w1] = array[
                src_h0:src_h1, src_w0:src_w1
            ]
        return output

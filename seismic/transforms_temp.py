from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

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

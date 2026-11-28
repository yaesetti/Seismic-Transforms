from typing import Optional, Tuple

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

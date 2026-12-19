"""Decode camera-trap images and measure pixel quality at a common scale."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from scipy import ndimage

from .config import VisionSettings

Box = tuple[float, float, float, float]
TILE_BOXES: tuple[Box, ...] = (
    (0, 0, 0.5, 0.5), (0.5, 0, 1, 0.5), (0, 0.5, 0.5, 1), (0.5, 0.5, 1, 1),
)


def load_image(path: Path) -> Image.Image:
    """Fully decode a frame and return an EXIF-oriented, three-channel image."""
    with Image.open(path) as frame:
        frame.load()
        return ImageOps.exif_transpose(frame).convert("RGB")


def _crop(image: Image.Image, bounds: Box) -> Image.Image:
    width, height = image.size
    left, top, right, bottom = bounds
    x0, y0 = int(left * width), int(top * height)
    return image.crop((x0, y0, max(x0 + 1, int(right * width)), max(y0 + 1, int(bottom * height))))


def image_views(image: Image.Image) -> list[Image.Image]:
    """Return full, centre, and four row-major spatial views."""
    return [image, _crop(image, (0.25, 0.25, 0.75, 0.75)), *(_crop(image, box) for box in TILE_BOXES)]


def pixel_quality(image: Image.Image, settings: VisionSettings) -> dict[str, float]:
    """Measure sharpness, illumination, and the central low-texture fraction."""
    # Use a common analysis scale while keeping the whole field of view.
    gray = image.convert("L")
    native = np.asarray(gray)
    size = settings.image_size_px
    scale = size / max(gray.size)
    shape = tuple(max(1, round(axis * scale)) for axis in gray.size)
    gray = gray.resize(shape, Image.Resampling.BICUBIC)
    pixels = np.asarray(gray, dtype=np.float32) / 255
    laplacian = ndimage.laplace(pixels)
    dx = ndimage.sobel(pixels, axis=1) / 8
    dy = ndimage.sobel(pixels, axis=0) / 8
    edges = (np.hypot(dx, dy) >= settings.edge_threshold).astype(np.float32)
    density = ndimage.uniform_filter(edges, size=9)
    height, width = pixels.shape
    center = density[height // 4:height - height // 4, width // 4:width - width // 4]
    return {
        "laplacian_variance": float(laplacian.var()),
        "brightness": float(pixels.mean()),
        "contrast": float(pixels.std()),
        "overexposure_ratio": float((native >= 250).mean()),
        "central_low_texture": float((center < settings.low_texture_density).mean()),
    }


def blur_score(value: float, clean_reference: np.ndarray) -> float:
    """Return the empirical midrank percentile, with higher scores for sharper images."""
    lower = np.searchsorted(clean_reference, value, side="left")
    upper = np.searchsorted(clean_reference, value, side="right")
    return float((lower + upper) / (2 * len(clean_reference)))


def degrade_image(image: Image.Image, kind: str, level: int, *, seed: int = 42) -> Image.Image:
    """Apply Gaussian blur, a seeded 10/25/40% mask, or dimming at levels 1–3."""
    if level not in (1, 2, 3):
        raise ValueError("Image degradation level must be 1, 2, or 3")
    if kind == "blur":
        radius = (1.5, 3.5, 7.0)[level - 1] * min(image.size) / 224
        return image.filter(ImageFilter.GaussianBlur(radius))
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance((0.75, 0.50, 0.25)[level - 1])
    if kind == "occlusion":
        fraction = np.sqrt((0.10, 0.25, 0.40)[level - 1])
        width, height = image.size
        mask_w, mask_h = max(1, round(width * fraction)), max(1, round(height * fraction))
        center_x, center_y = np.random.default_rng(seed).uniform(0.34, 0.66, size=2)
        left = max(0, min(width - mask_w, round(center_x * width - mask_w / 2)))
        top = max(0, min(height - mask_h, round(center_y * height - mask_h / 2)))
        result = image.convert("RGB")
        result.paste((127, 127, 127), (left, top, left + mask_w, top + mask_h))
        return result
    raise ValueError(f"Unsupported image degradation {kind!r}")

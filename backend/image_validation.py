from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImageValidation:
    accepted: bool
    reason: str


REJECTION_REASON = (
    "The uploaded image does not appear to be a suitable dermatological image. "
    "Please upload a clear skin-lesion image."
)


def _skin_pixel_mask(rgb: np.ndarray) -> np.ndarray:
    red = rgb[..., 0].astype(np.float32)
    green = rgb[..., 1].astype(np.float32)
    blue = rgb[..., 2].astype(np.float32)
    return (
        (red > 70)
        & (green > 35)
        & (blue > 20)
        & (red > green)
        & (green > blue * 0.75)
        & ((red - green) > 8)
        & ((red - blue) > 15)
    )


def validate_dermatology_image(image: Image.Image) -> ImageValidation:
    """Conservative, replaceable gate that runs before closed-set classification.

    This is intentionally independent from the trained seven-class model. It uses
    broad skin-composition and image-quality signals to reject obvious unrelated
    inputs; a trained skin-vs-non-skin validator can replace this function later.
    """
    if image.width < 64 or image.height < 64:
        return ImageValidation(False, REJECTION_REASON)

    sample = np.asarray(image.resize((128, 128), Image.Resampling.BILINEAR).convert("RGB"))
    skin_ratio = float(_skin_pixel_mask(sample).mean())
    luminance = sample.astype(np.float32).mean(axis=2)
    color_spread = float(sample.astype(np.float32).std(axis=2).mean())
    luminance_spread = float(luminance.std())

    # Dermatology photos generally contain a meaningful skin-colored field and
    # enough local variation to distinguish a lesion from a blank/document image.
    if skin_ratio < 0.18 or color_spread < 7.0 or luminance_spread < 8.0:
        return ImageValidation(False, REJECTION_REASON)

    return ImageValidation(True, "Image accepted - ready for analysis")

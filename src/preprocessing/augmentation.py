"""
DataParse — Synthetic Image Augmentation Pipeline

Simulates harsh real-world mobile camera capture conditions to
make the training dataset more robust. Each transform is independently
configurable and composable.

Augmentation transforms (from the spec):
1. Random rotation (±15°)
2. Motion blur (simulates camera shake)
3. Brightness/contrast jitter
4. Perspective warping (simulates camera angle)
5. Synthetic shadow overlays (simulates uneven lighting)
6. Gaussian noise injection
7. JPEG compression artifacts

Usage:
    from src.preprocessing.augmentation import augment_image, AugmentConfig
    config = AugmentConfig(rotation_range=15, enable_shadows=True)
    augmented = augment_image(image, config)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class AugmentConfig:
    """Configuration for the augmentation pipeline.

    Each parameter controls whether and how aggressively a
    particular augmentation is applied.
    """

    # Rotation
    enable_rotation: bool = True
    rotation_range: float = 15.0  # ±degrees

    # Motion blur
    enable_motion_blur: bool = True
    motion_blur_kernel_range: tuple[int, int] = (3, 9)  # kernel size range (odd)

    # Brightness/contrast jitter
    enable_brightness_jitter: bool = True
    brightness_range: tuple[float, float] = (-40.0, 40.0)  # additive
    contrast_range: tuple[float, float] = (0.7, 1.3)  # multiplicative

    # Perspective warp
    enable_perspective: bool = True
    perspective_intensity: float = 0.05  # max displacement fraction

    # Synthetic shadows
    enable_shadows: bool = True
    shadow_intensity_range: tuple[float, float] = (0.3, 0.7)  # darkness multiplier
    shadow_count_range: tuple[int, int] = (1, 3)

    # Gaussian noise
    enable_noise: bool = True
    noise_std_range: tuple[float, float] = (5.0, 25.0)

    # JPEG compression artifacts
    enable_jpeg_artifacts: bool = True
    jpeg_quality_range: tuple[int, int] = (30, 80)

    # Random seed for reproducibility (None = random)
    seed: Optional[int] = None


@dataclass
class AugmentResult:
    """Result of augmentation with metadata about transforms applied."""

    image: np.ndarray
    transforms_applied: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        """Save augmented image to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.image)
        return path


# ============================================================
# Individual Augmentation Transforms
# ============================================================


def random_rotation(
    img: np.ndarray,
    rng: np.random.Generator,
    angle_range: float = 15.0,
) -> tuple[np.ndarray, float]:
    """Apply random rotation within ±angle_range degrees.

    Expands image bounds to avoid cropping content.

    Args:
        img: Input BGR image.
        rng: NumPy random generator.
        angle_range: Maximum rotation angle in degrees.

    Returns:
        Tuple of (rotated image, applied angle).
    """
    angle = rng.uniform(-angle_range, angle_range)
    h, w = img.shape[:2]
    center = (w // 2, h // 2)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Expand bounds
    cos_val = abs(matrix[0, 0])
    sin_val = abs(matrix[0, 1])
    new_w = int(h * sin_val + w * cos_val)
    new_h = int(h * cos_val + w * sin_val)
    matrix[0, 2] += (new_w - w) / 2
    matrix[1, 2] += (new_h - h) / 2

    rotated = cv2.warpAffine(
        img, matrix, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, angle


def motion_blur(
    img: np.ndarray,
    rng: np.random.Generator,
    kernel_range: tuple[int, int] = (3, 9),
) -> tuple[np.ndarray, int]:
    """Apply directional motion blur to simulate camera shake.

    Args:
        img: Input BGR image.
        rng: NumPy random generator.
        kernel_range: Range of blur kernel sizes (odd numbers).

    Returns:
        Tuple of (blurred image, kernel size used).
    """
    # Pick a random odd kernel size
    k = rng.integers(kernel_range[0], kernel_range[1] + 1)
    if k % 2 == 0:
        k += 1

    # Random direction (horizontal, vertical, or diagonal)
    direction = rng.integers(0, 3)

    kernel = np.zeros((k, k), dtype=np.float32)

    if direction == 0:  # Horizontal
        kernel[k // 2, :] = 1.0
    elif direction == 1:  # Vertical
        kernel[:, k // 2] = 1.0
    else:  # Diagonal
        np.fill_diagonal(kernel, 1.0)

    kernel /= kernel.sum()

    blurred = cv2.filter2D(img, -1, kernel)
    return blurred, int(k)


def brightness_contrast_jitter(
    img: np.ndarray,
    rng: np.random.Generator,
    brightness_range: tuple[float, float] = (-40.0, 40.0),
    contrast_range: tuple[float, float] = (0.7, 1.3),
) -> tuple[np.ndarray, float, float]:
    """Randomly adjust brightness and contrast.

    Args:
        img: Input BGR image.
        rng: NumPy random generator.
        brightness_range: Additive brightness offset range.
        contrast_range: Multiplicative contrast factor range.

    Returns:
        Tuple of (adjusted image, brightness offset, contrast factor).
    """
    brightness = rng.uniform(brightness_range[0], brightness_range[1])
    contrast = rng.uniform(contrast_range[0], contrast_range[1])

    adjusted = img.astype(np.float32)
    adjusted = adjusted * contrast + brightness
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)

    return adjusted, float(brightness), float(contrast)


def perspective_warp(
    img: np.ndarray,
    rng: np.random.Generator,
    intensity: float = 0.05,
) -> tuple[np.ndarray, float]:
    """Apply random perspective warp to simulate camera angle.

    Displaces the four corner points randomly to create a
    trapezoidal distortion.

    Args:
        img: Input BGR image.
        rng: NumPy random generator.
        intensity: Max displacement as fraction of image dimension.

    Returns:
        Tuple of (warped image, actual intensity used).
    """
    h, w = img.shape[:2]
    max_disp_x = int(w * intensity)
    max_disp_y = int(h * intensity)

    if max_disp_x < 1 or max_disp_y < 1:
        return img.copy(), 0.0

    # Original corners: top-left, top-right, bottom-right, bottom-left
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])

    # Displaced corners
    dst_pts = np.float32([
        [rng.integers(0, max_disp_x), rng.integers(0, max_disp_y)],
        [w - rng.integers(0, max_disp_x), rng.integers(0, max_disp_y)],
        [w - rng.integers(0, max_disp_x), h - rng.integers(0, max_disp_y)],
        [rng.integers(0, max_disp_x), h - rng.integers(0, max_disp_y)],
    ])

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(img, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return warped, intensity


def synthetic_shadows(
    img: np.ndarray,
    rng: np.random.Generator,
    intensity_range: tuple[float, float] = (0.3, 0.7),
    count_range: tuple[int, int] = (1, 3),
) -> tuple[np.ndarray, int]:
    """Overlay synthetic shadow bands to simulate uneven lighting.

    Creates randomly positioned gradient shadow strips that
    darken portions of the image.

    Args:
        img: Input BGR image.
        rng: NumPy random generator.
        intensity_range: Shadow darkness (0=black, 1=transparent).
        count_range: Number of shadow bands to apply.

    Returns:
        Tuple of (shadowed image, number of shadows applied).
    """
    result = img.astype(np.float32)
    h, w = img.shape[:2]
    num_shadows = rng.integers(count_range[0], count_range[1] + 1)

    for _ in range(num_shadows):
        intensity = rng.uniform(intensity_range[0], intensity_range[1])

        # Random shadow band orientation (horizontal or vertical)
        if rng.random() > 0.5:
            # Horizontal band
            band_start = rng.integers(0, int(h * 0.7))
            band_width = rng.integers(int(h * 0.1), int(h * 0.4))
            band_end = min(band_start + band_width, h)

            # Create gradient mask
            mask = np.ones((h, w), dtype=np.float32)
            gradient = np.linspace(1.0, intensity, band_end - band_start)
            half = len(gradient) // 2
            gradient[half:] = np.linspace(intensity, 1.0, len(gradient) - half)
            mask[band_start:band_end, :] = gradient[:, np.newaxis]
        else:
            # Vertical band
            band_start = rng.integers(0, int(w * 0.7))
            band_width = rng.integers(int(w * 0.1), int(w * 0.4))
            band_end = min(band_start + band_width, w)

            mask = np.ones((h, w), dtype=np.float32)
            gradient = np.linspace(1.0, intensity, band_end - band_start)
            half = len(gradient) // 2
            gradient[half:] = np.linspace(intensity, 1.0, len(gradient) - half)
            mask[:, band_start:band_end] = gradient[np.newaxis, :]

        # Apply shadow to all channels
        for c in range(3):
            result[:, :, c] *= mask

    result = np.clip(result, 0, 255).astype(np.uint8)
    return result, int(num_shadows)


def gaussian_noise(
    img: np.ndarray,
    rng: np.random.Generator,
    std_range: tuple[float, float] = (5.0, 25.0),
) -> tuple[np.ndarray, float]:
    """Add random Gaussian noise.

    Args:
        img: Input BGR image.
        rng: NumPy random generator.
        std_range: Range of noise standard deviation.

    Returns:
        Tuple of (noisy image, noise std used).
    """
    std = rng.uniform(std_range[0], std_range[1])
    noise = rng.normal(0, std, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy, float(std)


def jpeg_artifacts(
    img: np.ndarray,
    rng: np.random.Generator,
    quality_range: tuple[int, int] = (30, 80),
) -> tuple[np.ndarray, int]:
    """Simulate JPEG compression artifacts by encoding/decoding.

    Args:
        img: Input BGR image.
        rng: NumPy random generator.
        quality_range: JPEG quality range (lower = more artifacts).

    Returns:
        Tuple of (degraded image, quality level used).
    """
    quality = int(rng.integers(quality_range[0], quality_range[1] + 1))
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded = cv2.imencode(".jpg", img, encode_param)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded, quality


# ============================================================
# Full Augmentation Pipeline
# ============================================================


def augment_image(
    img: np.ndarray,
    config: Optional[AugmentConfig] = None,
) -> AugmentResult:
    """Apply the full augmentation pipeline with random transforms.

    Each enabled transform has a probability of being applied
    (not all transforms fire every time, to create variety).

    Args:
        img: Input BGR image.
        config: Augmentation configuration. Uses defaults if None.

    Returns:
        AugmentResult with augmented image and metadata.
    """
    if config is None:
        config = AugmentConfig()

    rng = np.random.default_rng(config.seed)
    result = img.copy()
    transforms = []
    params = {}

    # 1. Rotation (80% chance)
    if config.enable_rotation and rng.random() < 0.8:
        result, angle = random_rotation(result, rng, config.rotation_range)
        transforms.append(f"rotate({angle:.1f}°)")
        params["rotation_angle"] = angle

    # 2. Perspective warp (50% chance)
    if config.enable_perspective and rng.random() < 0.5:
        result, intensity = perspective_warp(result, rng, config.perspective_intensity)
        transforms.append(f"perspective({intensity:.3f})")
        params["perspective_intensity"] = intensity

    # 3. Motion blur (40% chance)
    if config.enable_motion_blur and rng.random() < 0.4:
        result, kernel_size = motion_blur(result, rng, config.motion_blur_kernel_range)
        transforms.append(f"motion_blur(k={kernel_size})")
        params["motion_blur_kernel"] = kernel_size

    # 4. Brightness/contrast jitter (70% chance)
    if config.enable_brightness_jitter and rng.random() < 0.7:
        result, brightness, contrast = brightness_contrast_jitter(
            result, rng, config.brightness_range, config.contrast_range
        )
        transforms.append(f"brightness({brightness:.0f}, {contrast:.2f})")
        params["brightness"] = brightness
        params["contrast"] = contrast

    # 5. Shadows (30% chance)
    if config.enable_shadows and rng.random() < 0.3:
        result, num_shadows = synthetic_shadows(
            result, rng, config.shadow_intensity_range, config.shadow_count_range
        )
        transforms.append(f"shadows({num_shadows})")
        params["shadow_count"] = num_shadows

    # 6. Gaussian noise (50% chance)
    if config.enable_noise and rng.random() < 0.5:
        result, noise_std = gaussian_noise(result, rng, config.noise_std_range)
        transforms.append(f"noise(σ={noise_std:.1f})")
        params["noise_std"] = noise_std

    # 7. JPEG artifacts (40% chance)
    if config.enable_jpeg_artifacts and rng.random() < 0.4:
        result, quality = jpeg_artifacts(result, rng, config.jpeg_quality_range)
        transforms.append(f"jpeg(q={quality})")
        params["jpeg_quality"] = quality

    if not transforms:
        transforms.append("none")

    return AugmentResult(
        image=result,
        transforms_applied=transforms,
        params=params,
    )


def generate_augmented_variants(
    img: np.ndarray,
    num_variants: int = 3,
    config: Optional[AugmentConfig] = None,
    base_seed: Optional[int] = None,
) -> list[AugmentResult]:
    """Generate multiple augmented variants of a single image.

    Each variant uses a different random seed for unique combinations.

    Args:
        img: Input BGR image.
        num_variants: Number of augmented copies to generate.
        config: Base augmentation config (seed will be overridden).
        base_seed: Base seed for reproducibility. Each variant
            uses base_seed + i as its seed.

    Returns:
        List of AugmentResult objects.
    """
    if config is None:
        config = AugmentConfig()

    results = []
    for i in range(num_variants):
        variant_config = AugmentConfig(
            enable_rotation=config.enable_rotation,
            rotation_range=config.rotation_range,
            enable_motion_blur=config.enable_motion_blur,
            motion_blur_kernel_range=config.motion_blur_kernel_range,
            enable_brightness_jitter=config.enable_brightness_jitter,
            brightness_range=config.brightness_range,
            contrast_range=config.contrast_range,
            enable_perspective=config.enable_perspective,
            perspective_intensity=config.perspective_intensity,
            enable_shadows=config.enable_shadows,
            shadow_intensity_range=config.shadow_intensity_range,
            shadow_count_range=config.shadow_count_range,
            enable_noise=config.enable_noise,
            noise_std_range=config.noise_std_range,
            enable_jpeg_artifacts=config.enable_jpeg_artifacts,
            jpeg_quality_range=config.jpeg_quality_range,
            seed=(base_seed + i) if base_seed is not None else None,
        )
        results.append(augment_image(img, variant_config))

    return results

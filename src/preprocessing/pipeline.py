"""
DataParse — OpenCV Image Preprocessing Pipeline

Automated preprocessing pipeline for receipt/invoice images:
1. Load & validate image
2. Resize to standard max dimension
3. Deskew (correct rotation/tilt)
4. Denoise (remove background noise)
5. Contrast normalization (CLAHE)
6. Optional adaptive thresholding (for degraded scans)

Each function operates on a numpy array (BGR format from OpenCV)
and returns a processed numpy array. The pipeline composes them
in sequence.

Usage:
    from src.preprocessing.pipeline import preprocess_image
    result = preprocess_image("path/to/receipt.jpg")
    result.save("output.png")
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


@dataclass
class PreprocessResult:
    """Result of preprocessing pipeline with metadata."""

    image: np.ndarray
    original_size: tuple[int, int]
    final_size: tuple[int, int]
    deskew_angle: float
    steps_applied: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        """Save processed image to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.image)
        return path

    def to_pil(self) -> Image.Image:
        """Convert to PIL Image (RGB)."""
        return Image.fromarray(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))


# ============================================================
# Individual Transform Functions
# ============================================================


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk as a BGR numpy array.

    Args:
        path: Path to image file (PNG, JPEG, TIFF, WebP).

    Returns:
        BGR numpy array.

    Raises:
        FileNotFoundError: If the image file doesn't exist.
        ValueError: If the image cannot be decoded.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")

    return img


def resize_image(
    img: np.ndarray, max_dimension: int = 2048
) -> np.ndarray:
    """Resize image so its largest dimension doesn't exceed max_dimension.

    Maintains aspect ratio. Only downscales — never upscales.

    Args:
        img: Input BGR image.
        max_dimension: Maximum allowed width or height.

    Returns:
        Resized image (or original if already within bounds).
    """
    h, w = img.shape[:2]
    max_dim = max(h, w)

    if max_dim <= max_dimension:
        return img.copy()

    scale = max_dimension / max_dim
    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def deskew(img: np.ndarray, max_angle: float = 15.0) -> tuple[np.ndarray, float]:
    """Detect and correct document skew angle.

    Uses Hough Line Transform on edges to detect the dominant
    line angle and rotates to correct it.

    Args:
        img: Input BGR image.
        max_angle: Maximum skew angle to correct (degrees).
            Images tilted beyond this are left unchanged.

    Returns:
        Tuple of (corrected image, detected angle in degrees).
    """
    # Convert to grayscale for edge detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Dilate edges to connect nearby fragments
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Detect lines using probabilistic Hough transform
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=img.shape[1] // 8,  # Min length = 1/8 of width
        maxLineGap=10,
    )

    if lines is None or len(lines) == 0:
        return img.copy(), 0.0

    # Calculate angles of all detected lines
    # OpenCV 5.0 returns shape (N, 4); OpenCV 4.x returns (N, 1, 4)
    if lines.ndim == 3:
        lines = lines.reshape(-1, 4)
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) > 0:  # Avoid vertical lines
            angle = np.degrees(np.arctan2(dy, dx))
            # Only consider near-horizontal lines (±45°)
            if abs(angle) < 45:
                angles.append(angle)

    if not angles:
        return img.copy(), 0.0

    # Use median angle (robust to outliers)
    median_angle = float(np.median(angles))

    # Only correct if within threshold
    if abs(median_angle) > max_angle:
        return img.copy(), median_angle

    if abs(median_angle) < 0.3:  # Don't bother for tiny angles
        return img.copy(), 0.0

    # Rotate to correct skew
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)

    # Calculate new image bounds to avoid cropping
    cos_val = abs(rotation_matrix[0, 0])
    sin_val = abs(rotation_matrix[0, 1])
    new_w = int(h * sin_val + w * cos_val)
    new_h = int(h * cos_val + w * sin_val)

    # Adjust rotation matrix for the new bounds
    rotation_matrix[0, 2] += (new_w - w) / 2
    rotation_matrix[1, 2] += (new_h - h) / 2

    rotated = cv2.warpAffine(
        img,
        rotation_matrix,
        (new_w, new_h),
        borderMode=cv2.BORDER_REPLICATE,
    )

    return rotated, median_angle


def denoise(img: np.ndarray, strength: int = 10) -> np.ndarray:
    """Remove noise using Non-Local Means Denoising.

    Uses fastNlMeansDenoisingColored for color images, which
    preserves edges while smoothing noise.

    Args:
        img: Input BGR image.
        strength: Filter strength (higher = more smoothing, 3-15 typical).

    Returns:
        Denoised image.
    """
    # Use positional args for OpenCV 5.0 compatibility
    # Signature: src, dst, h, hForColoredComponents, templateWindowSize, searchWindowSize
    return cv2.fastNlMeansDenoisingColored(
        img, None, strength, strength, 7, 21
    )


def normalize_contrast(img: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Improves local contrast without amplifying noise. Works on
    the L channel of LAB color space to preserve colors.

    Args:
        img: Input BGR image.
        clip_limit: Threshold for contrast limiting (1.0-4.0 typical).

    Returns:
        Contrast-normalized image.
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    # Apply CLAHE to the L (lightness) channel only
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])

    # Convert back to BGR
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def adaptive_threshold(
    img: np.ndarray, block_size: int = 15, c_value: int = 10
) -> np.ndarray:
    """Apply adaptive thresholding for degraded/low-contrast scans.

    Converts to binary (black text on white background) using
    local adaptive thresholding. This is aggressive — use only
    for badly degraded images.

    Args:
        img: Input BGR image.
        block_size: Size of neighbourhood for threshold calculation (odd number).
        c_value: Constant subtracted from the mean.

    Returns:
        Binary thresholded image (still 3-channel BGR for pipeline compatibility).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    binary = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=block_size,
        C=c_value,
    )

    # Convert back to 3-channel for pipeline compatibility
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def sharpen(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Apply unsharp masking to sharpen text edges.

    Args:
        img: Input BGR image.
        strength: Sharpening strength (0.5-2.0 typical).

    Returns:
        Sharpened image.
    """
    # Create Gaussian blur
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=3)

    # Unsharp mask: original + strength * (original - blurred)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)

    return sharpened


# ============================================================
# Full Pipeline
# ============================================================


def preprocess_image(
    path: str | Path,
    max_dimension: int = 2048,
    do_deskew: bool = True,
    do_denoise: bool = True,
    denoise_strength: int = 7,
    do_contrast: bool = True,
    contrast_clip: float = 2.0,
    do_sharpen: bool = True,
    sharpen_strength: float = 0.5,
    do_threshold: bool = False,  # Off by default — aggressive
) -> PreprocessResult:
    """Run the full preprocessing pipeline on a document image.

    Args:
        path: Path to the input image.
        max_dimension: Max width/height for resize.
        do_deskew: Whether to correct document skew.
        do_denoise: Whether to apply denoising.
        denoise_strength: Denoising filter strength.
        do_contrast: Whether to apply CLAHE contrast normalization.
        contrast_clip: CLAHE clip limit.
        do_sharpen: Whether to apply sharpening.
        sharpen_strength: Sharpening strength.
        do_threshold: Whether to apply adaptive thresholding (aggressive).

    Returns:
        PreprocessResult with processed image and metadata.
    """
    # 1. Load
    img = load_image(path)
    original_size = (img.shape[1], img.shape[0])  # (width, height)
    steps = ["load"]

    # 2. Resize
    img = resize_image(img, max_dimension)
    steps.append("resize")

    # 3. Deskew
    deskew_angle = 0.0
    if do_deskew:
        img, deskew_angle = deskew(img)
        if abs(deskew_angle) > 0.3:
            steps.append(f"deskew({deskew_angle:.1f}°)")
        else:
            steps.append("deskew(none needed)")

    # 4. Denoise
    if do_denoise:
        img = denoise(img, strength=denoise_strength)
        steps.append("denoise")

    # 5. Contrast normalization
    if do_contrast:
        img = normalize_contrast(img, clip_limit=contrast_clip)
        steps.append("contrast")

    # 6. Sharpen
    if do_sharpen:
        img = sharpen(img, strength=sharpen_strength)
        steps.append("sharpen")

    # 7. Adaptive threshold (optional, aggressive)
    if do_threshold:
        img = adaptive_threshold(img)
        steps.append("threshold")

    final_size = (img.shape[1], img.shape[0])

    return PreprocessResult(
        image=img,
        original_size=original_size,
        final_size=final_size,
        deskew_angle=deskew_angle,
        steps_applied=steps,
    )

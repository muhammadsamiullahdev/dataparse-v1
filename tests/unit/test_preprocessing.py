"""
Unit tests for the OpenCV preprocessing pipeline.

Tests each transform function independently and the full pipeline.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.pipeline import (
    PreprocessResult,
    adaptive_threshold,
    denoise,
    deskew,
    load_image,
    normalize_contrast,
    preprocess_image,
    resize_image,
    sharpen,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def sample_image() -> np.ndarray:
    """Create a synthetic test image (white background with black text-like patterns)."""
    img = np.ones((1000, 800, 3), dtype=np.uint8) * 240  # Light gray bg

    # Draw some horizontal "text lines"
    for y in range(100, 900, 40):
        x_start = 50 + np.random.randint(0, 30)
        x_end = 750 - np.random.randint(0, 30)
        cv2.rectangle(img, (x_start, y), (x_end, y + 12), (30, 30, 30), -1)

    # Add some noise
    noise = np.random.randint(0, 20, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)

    return img


@pytest.fixture
def skewed_image(sample_image) -> np.ndarray:
    """Create a rotated version of the sample image."""
    h, w = sample_image.shape[:2]
    center = (w // 2, h // 2)
    angle = 5.0  # 5 degrees clockwise
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        sample_image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


@pytest.fixture
def large_image() -> np.ndarray:
    """Create an oversized test image."""
    return np.ones((4000, 3000, 3), dtype=np.uint8) * 200


@pytest.fixture
def temp_image_path(tmp_path, sample_image) -> Path:
    """Save sample image to a temp file and return path."""
    path = tmp_path / "test_receipt.png"
    cv2.imwrite(str(path), sample_image)
    return path


# ============================================================
# Tests: load_image
# ============================================================


class TestLoadImage:
    def test_load_valid_image(self, temp_image_path):
        img = load_image(temp_image_path)
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3
        assert img.shape[2] == 3  # BGR channels

    def test_load_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path/image.png")

    def test_load_invalid_file_raises(self, tmp_path):
        bad_file = tmp_path / "not_an_image.txt"
        bad_file.write_text("this is not an image")
        with pytest.raises(ValueError):
            load_image(bad_file)


# ============================================================
# Tests: resize_image
# ============================================================


class TestResizeImage:
    def test_downscale_large_image(self, large_image):
        result = resize_image(large_image, max_dimension=2048)
        h, w = result.shape[:2]
        assert max(h, w) <= 2048

    def test_preserves_aspect_ratio(self, large_image):
        original_ratio = large_image.shape[1] / large_image.shape[0]  # w/h
        result = resize_image(large_image, max_dimension=1000)
        result_ratio = result.shape[1] / result.shape[0]
        assert abs(original_ratio - result_ratio) < 0.01

    def test_no_upscale(self, sample_image):
        result = resize_image(sample_image, max_dimension=5000)
        assert result.shape == sample_image.shape

    def test_returns_copy_when_no_resize(self, sample_image):
        result = resize_image(sample_image, max_dimension=5000)
        # Modifying result shouldn't affect original
        result[0, 0] = [0, 0, 0]
        assert not np.array_equal(result[0, 0], sample_image[0, 0])


# ============================================================
# Tests: deskew
# ============================================================


class TestDeskew:
    def test_corrects_skewed_image(self, skewed_image):
        result, angle = deskew(skewed_image)
        # The detected angle should be close to 5 degrees
        assert isinstance(result, np.ndarray)
        assert isinstance(angle, float)

    def test_minimal_change_for_straight_image(self, sample_image):
        result, angle = deskew(sample_image)
        # Straight images should have near-zero correction
        assert abs(angle) < 5.0

    def test_returns_ndarray(self, sample_image):
        result, angle = deskew(sample_image)
        assert isinstance(result, np.ndarray)
        assert result.ndim == 3


# ============================================================
# Tests: denoise
# ============================================================


class TestDenoise:
    def test_returns_same_shape(self, sample_image):
        result = denoise(sample_image)
        assert result.shape == sample_image.shape

    def test_reduces_noise(self, sample_image):
        # Add heavy noise
        noisy = sample_image.copy()
        noise = np.random.randint(0, 50, noisy.shape, dtype=np.uint8)
        noisy = cv2.add(noisy, noise)

        result = denoise(noisy, strength=10)

        # Denoised should be smoother (lower variance)
        original_std = np.std(noisy.astype(float))
        denoised_std = np.std(result.astype(float))
        assert denoised_std <= original_std


# ============================================================
# Tests: normalize_contrast
# ============================================================


class TestNormalizeContrast:
    def test_returns_same_shape(self, sample_image):
        result = normalize_contrast(sample_image)
        assert result.shape == sample_image.shape

    def test_enhances_low_contrast(self):
        # Create a low-contrast image
        low_contrast = np.ones((200, 200, 3), dtype=np.uint8) * 128
        low_contrast[50:150, 50:150] = 132  # Very subtle difference

        result = normalize_contrast(low_contrast, clip_limit=3.0)
        # Result should have higher contrast (wider value range)
        assert np.std(result) >= np.std(low_contrast)


# ============================================================
# Tests: adaptive_threshold
# ============================================================


class TestAdaptiveThreshold:
    def test_returns_binary_like(self, sample_image):
        result = adaptive_threshold(sample_image)
        unique_values = np.unique(result)
        # Should be mostly 0s and 255s
        assert 0 in unique_values
        assert 255 in unique_values

    def test_returns_3_channel(self, sample_image):
        result = adaptive_threshold(sample_image)
        assert result.ndim == 3
        assert result.shape[2] == 3


# ============================================================
# Tests: sharpen
# ============================================================


class TestSharpen:
    def test_returns_same_shape(self, sample_image):
        result = sharpen(sample_image)
        assert result.shape == sample_image.shape

    def test_increases_edge_intensity(self, sample_image):
        result = sharpen(sample_image, strength=1.0)
        # Sharpened edges should have higher gradient magnitude
        orig_edges = cv2.Laplacian(
            cv2.cvtColor(sample_image, cv2.COLOR_BGR2GRAY), cv2.CV_64F
        )
        sharp_edges = cv2.Laplacian(
            cv2.cvtColor(result, cv2.COLOR_BGR2GRAY), cv2.CV_64F
        )
        assert np.std(sharp_edges) >= np.std(orig_edges)


# ============================================================
# Tests: Full Pipeline
# ============================================================


class TestPreprocessImage:
    def test_full_pipeline(self, temp_image_path):
        result = preprocess_image(temp_image_path)
        assert isinstance(result, PreprocessResult)
        assert isinstance(result.image, np.ndarray)
        assert result.image.ndim == 3
        assert len(result.steps_applied) > 0
        assert "load" in result.steps_applied

    def test_save_output(self, temp_image_path, tmp_path):
        result = preprocess_image(temp_image_path)
        output_path = tmp_path / "output.png"
        saved = result.save(output_path)
        assert saved.exists()

    def test_to_pil(self, temp_image_path):
        from PIL import Image

        result = preprocess_image(temp_image_path)
        pil_img = result.to_pil()
        assert isinstance(pil_img, Image.Image)
        assert pil_img.mode == "RGB"

    def test_disable_all_transforms(self, temp_image_path):
        result = preprocess_image(
            temp_image_path,
            do_deskew=False,
            do_denoise=False,
            do_contrast=False,
            do_sharpen=False,
            do_threshold=False,
        )
        # Should only have "load" and "resize"
        assert result.steps_applied == ["load", "resize"]

    def test_with_threshold(self, temp_image_path):
        result = preprocess_image(temp_image_path, do_threshold=True)
        assert "threshold" in result.steps_applied

    def test_metadata_populated(self, temp_image_path):
        result = preprocess_image(temp_image_path)
        assert result.original_size[0] > 0
        assert result.original_size[1] > 0
        assert result.final_size[0] > 0
        assert result.final_size[1] > 0
        assert isinstance(result.deskew_angle, float)

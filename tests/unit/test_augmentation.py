"""
Unit tests for the synthetic augmentation pipeline.

Tests each transform independently and the full pipeline.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.augmentation import (
    AugmentConfig,
    AugmentResult,
    augment_image,
    brightness_contrast_jitter,
    gaussian_noise,
    generate_augmented_variants,
    jpeg_artifacts,
    motion_blur,
    perspective_warp,
    random_rotation,
    synthetic_shadows,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def sample_image() -> np.ndarray:
    """Create a synthetic receipt-like test image."""
    img = np.ones((800, 600, 3), dtype=np.uint8) * 230

    # Simulated text lines
    for y in range(80, 700, 35):
        cv2.rectangle(img, (40, y), (560, y + 14), (20, 20, 20), -1)

    return img


@pytest.fixture
def rng() -> np.random.Generator:
    """Fixed-seed random generator for reproducibility."""
    return np.random.default_rng(42)


# ============================================================
# Tests: random_rotation
# ============================================================


class TestRandomRotation:
    def test_returns_image_and_angle(self, sample_image, rng):
        result, angle = random_rotation(sample_image, rng)
        assert isinstance(result, np.ndarray)
        assert isinstance(angle, float)

    def test_angle_within_range(self, sample_image):
        for seed in range(10):
            rng = np.random.default_rng(seed)
            _, angle = random_rotation(sample_image, rng, angle_range=15.0)
            assert -15.0 <= angle <= 15.0

    def test_preserves_channels(self, sample_image, rng):
        result, _ = random_rotation(sample_image, rng)
        assert result.ndim == 3
        assert result.shape[2] == 3


# ============================================================
# Tests: motion_blur
# ============================================================


class TestMotionBlur:
    def test_returns_image_and_kernel(self, sample_image, rng):
        result, kernel_size = motion_blur(sample_image, rng)
        assert isinstance(result, np.ndarray)
        assert isinstance(kernel_size, int)
        assert kernel_size % 2 == 1  # Must be odd

    def test_same_shape(self, sample_image, rng):
        result, _ = motion_blur(sample_image, rng)
        assert result.shape == sample_image.shape

    def test_blurs_image(self, sample_image, rng):
        result, _ = motion_blur(sample_image, rng, kernel_range=(7, 7))
        # Blurred image should have lower gradient magnitude
        orig_laplacian = cv2.Laplacian(
            cv2.cvtColor(sample_image, cv2.COLOR_BGR2GRAY), cv2.CV_64F
        )
        blur_laplacian = cv2.Laplacian(
            cv2.cvtColor(result, cv2.COLOR_BGR2GRAY), cv2.CV_64F
        )
        assert np.std(blur_laplacian) <= np.std(orig_laplacian)


# ============================================================
# Tests: brightness_contrast_jitter
# ============================================================


class TestBrightnessContrastJitter:
    def test_returns_three_values(self, sample_image, rng):
        result, brightness, contrast = brightness_contrast_jitter(sample_image, rng)
        assert isinstance(result, np.ndarray)
        assert isinstance(brightness, float)
        assert isinstance(contrast, float)

    def test_same_shape(self, sample_image, rng):
        result, _, _ = brightness_contrast_jitter(sample_image, rng)
        assert result.shape == sample_image.shape

    def test_values_in_range(self, sample_image, rng):
        result, _, _ = brightness_contrast_jitter(sample_image, rng)
        assert result.dtype == np.uint8
        assert result.min() >= 0
        assert result.max() <= 255


# ============================================================
# Tests: perspective_warp
# ============================================================


class TestPerspectiveWarp:
    def test_returns_image_and_intensity(self, sample_image, rng):
        result, intensity = perspective_warp(sample_image, rng)
        assert isinstance(result, np.ndarray)
        assert isinstance(intensity, float)

    def test_same_shape(self, sample_image, rng):
        result, _ = perspective_warp(sample_image, rng)
        assert result.shape == sample_image.shape


# ============================================================
# Tests: synthetic_shadows
# ============================================================


class TestSyntheticShadows:
    def test_returns_image_and_count(self, sample_image, rng):
        result, count = synthetic_shadows(sample_image, rng)
        assert isinstance(result, np.ndarray)
        assert isinstance(count, int)
        assert count >= 1

    def test_darkens_some_regions(self, sample_image, rng):
        result, _ = synthetic_shadows(
            sample_image, rng, intensity_range=(0.2, 0.4), count_range=(2, 3)
        )
        # Mean brightness should decrease (shadows darken)
        assert result.mean() <= sample_image.mean()


# ============================================================
# Tests: gaussian_noise
# ============================================================


class TestGaussianNoise:
    def test_returns_image_and_std(self, sample_image, rng):
        result, std = gaussian_noise(sample_image, rng)
        assert isinstance(result, np.ndarray)
        assert isinstance(std, float)
        assert std > 0

    def test_same_shape(self, sample_image, rng):
        result, _ = gaussian_noise(sample_image, rng)
        assert result.shape == sample_image.shape

    def test_adds_variation(self, sample_image, rng):
        result, _ = gaussian_noise(sample_image, rng, std_range=(20.0, 30.0))
        diff = np.abs(result.astype(float) - sample_image.astype(float))
        assert diff.mean() > 1.0  # Some pixels should change


# ============================================================
# Tests: jpeg_artifacts
# ============================================================


class TestJpegArtifacts:
    def test_returns_image_and_quality(self, sample_image, rng):
        result, quality = jpeg_artifacts(sample_image, rng)
        assert isinstance(result, np.ndarray)
        assert isinstance(quality, int)
        assert 1 <= quality <= 100

    def test_same_shape(self, sample_image, rng):
        result, _ = jpeg_artifacts(sample_image, rng)
        assert result.shape == sample_image.shape


# ============================================================
# Tests: Full Pipeline
# ============================================================


class TestAugmentImage:
    def test_default_config(self, sample_image):
        result = augment_image(sample_image)
        assert isinstance(result, AugmentResult)
        assert isinstance(result.image, np.ndarray)
        assert result.image.ndim == 3

    def test_with_seed_reproducible(self, sample_image):
        config = AugmentConfig(seed=42)
        result1 = augment_image(sample_image, config)
        config2 = AugmentConfig(seed=42)
        result2 = augment_image(sample_image, config2)
        assert np.array_equal(result1.image, result2.image)
        assert result1.transforms_applied == result2.transforms_applied

    def test_different_seeds_different_results(self, sample_image):
        r1 = augment_image(sample_image, AugmentConfig(seed=1))
        r2 = augment_image(sample_image, AugmentConfig(seed=2))
        # Very unlikely to be identical with different seeds
        assert not np.array_equal(r1.image, r2.image)

    def test_all_disabled(self, sample_image):
        config = AugmentConfig(
            enable_rotation=False,
            enable_motion_blur=False,
            enable_brightness_jitter=False,
            enable_perspective=False,
            enable_shadows=False,
            enable_noise=False,
            enable_jpeg_artifacts=False,
        )
        result = augment_image(sample_image, config)
        assert result.transforms_applied == ["none"]
        assert np.array_equal(result.image, sample_image)

    def test_save(self, sample_image, tmp_path):
        result = augment_image(sample_image, AugmentConfig(seed=42))
        path = result.save(tmp_path / "augmented.png")
        assert path.exists()


class TestGenerateAugmentedVariants:
    def test_generates_correct_count(self, sample_image):
        variants = generate_augmented_variants(sample_image, num_variants=5)
        assert len(variants) == 5

    def test_all_different(self, sample_image):
        variants = generate_augmented_variants(
            sample_image, num_variants=3, base_seed=0
        )
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                assert not np.array_equal(variants[i].image, variants[j].image)

    def test_reproducible_with_base_seed(self, sample_image):
        v1 = generate_augmented_variants(sample_image, num_variants=3, base_seed=42)
        v2 = generate_augmented_variants(sample_image, num_variants=3, base_seed=42)
        for a, b in zip(v1, v2):
            assert np.array_equal(a.image, b.image)

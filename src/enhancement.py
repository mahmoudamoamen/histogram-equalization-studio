from pathlib import Path
import cv2 as cv
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

try:
    matplotlib.use("TkAgg")
except Exception:
    pass


def image_fetch(path: str | Path) -> np.ndarray:
    """Load an image from a path as a uint8 grayscale OpenCV array."""
    resolved_path = Path(path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Image not found: {resolved_path}")
    if resolved_path.is_dir():
        raise IsADirectoryError(f"Expected a file, got a directory: {resolved_path}")

    img = cv.imread(str(resolved_path), cv.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(
            f"Failed to decode image (unsupported or corrupt file): {resolved_path}"
        )

    return img


def calculate_histogram(img: np.ndarray) -> np.ndarray:
    """Compute a 256-bin intensity histogram for a uint8 grayscale image."""
    return cv.calcHist(
        images=[img], channels=[0], mask=None, histSize=[256], ranges=[0, 256]
    )


def image_show(
    original_data: tuple[np.ndarray, np.ndarray],
    modified_data: tuple[np.ndarray, np.ndarray],
    modified_title: str = "Modified Image",
) -> None:
    """Display the original and modified images alongside their histograms."""
    original_img, original_hist = original_data
    modified_img, modified_hist = modified_data

    _, axes = plt.subplots(2, 2, figsize=(12, 7))

    axes[0, 0].imshow(original_img, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")

    axes[1, 0].plot(original_hist)
    axes[1, 0].set_title("Original Histogram")

    axes[0, 1].imshow(modified_img, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title(modified_title)
    axes[0, 1].axis("off")

    axes[1, 1].plot(modified_hist)
    axes[1, 1].set_title(f"{modified_title} Histogram")

    plt.tight_layout()
    plt.show()


def normal_equalizer(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply global histogram equalization."""
    equalized_img = cv.equalizeHist(img)
    return equalized_img, calculate_histogram(equalized_img)


def clahe_equalizer(
    img: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    clahe = cv.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    clahe_img = clahe.apply(img)
    return clahe_img, calculate_histogram(clahe_img)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Apply median filtering to remove noise."""
    return cv.medianBlur(img, ksize=ksize)


def median_equalization(
    img: np.ndarray, ksize: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Apply median filtering followed by global histogram equalization."""
    filtered_img = median_filter(img, ksize=ksize)
    return normal_equalizer(filtered_img)


def median_clahe_equalizer(
    img: np.ndarray, ksize: int = 3, clip_limit: float = 2.0, tile_size: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Apply median filtering first to remove noise, then CLAHE for local contrast."""
    filtered_img = median_filter(img, ksize=ksize)
    return clahe_equalizer(filtered_img, clip_limit=clip_limit, tile_size=tile_size)


ENHANCEMENT_METHODS = {
    "Normal Equalization": normal_equalizer,
    "CLAHE": clahe_equalizer,
    "Median + Equalization": median_equalization,
    "Median + CLAHE": median_clahe_equalizer,
}


if __name__ == "__main__":
    original_img = image_fetch("assets/images/x-ray.png")
    original_hist = calculate_histogram(original_img)

    enhanced_img, enhanced_hist = median_clahe_equalizer(original_img)
    image_show(
        original_data=(original_img, original_hist),
        modified_data=(enhanced_img, enhanced_hist),
        modified_title="Median + CLAHE Image",
    )

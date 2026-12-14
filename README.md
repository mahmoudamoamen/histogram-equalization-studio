# Histogram Equalization Studio

A Python desktop application built as a practical project for a **Digital Image Processing** course. The project addresses low local contrast in medical and underexposed images by combining adaptive histogram equalization with median filtering to enhance fine details without amplifying noise.

![Histogram Equalization Studio Preview](assets/preview.png)

## Project Objective

Standard Global Histogram Equalization stretches contrast across the entire image at once, which often washes out dark backgrounds in medical scans (such as X-rays) and amplifies existing noise. This application compares four enhancement pipelines side by side to demonstrate how **CLAHE** and **Median Filtering** preserve local details cleanly.

## Techniques Implemented

- **Global Histogram Equalization (`cv2.equalizeHist`):** Redistributes pixel intensities across the full `[0, 255]` dynamic range.
- **CLAHE (`cv2.createCLAHE`):** Divides the image into small tiles (`8x8`) and equalizes each region locally while clipping contrast (`clipLimit=2.0`) to prevent noise amplification.
- **Median + Global Equalization:** Applies a `3x3` median filter (`cv2.medianBlur`) to suppress salt-and-pepper noise before global equalization.
- **Median + CLAHE:** Applies median filtering first to remove impulse noise, followed by CLAHE to enhance local contrast cleanly.

## Libraries & Technologies Used

- **OpenCV (`opencv-python`):** Image loading, grayscale conversion, Global HE, CLAHE, median filtering, and 256-bin histogram computation (`cv2.calcHist`).
- **NumPy (`numpy`):** Numerical array operations for image matrices and intensity distributions.
- **Matplotlib (`matplotlib`):** Rendering `2x2` image and histogram plots embedded inside the desktop interface (`FigureCanvasTkAgg`).
- **Tkinter (`tkinter` / `ttk`):** Built-in Python GUI toolkit for window layout, file dialogs, algorithm selection, and image export.
- **Pathlib (`pathlib`):** Cross-platform file path resolution and validation.

## Project Structure

```text
histogram-equalization-studio/
├── assets/
│   ├── images/             # Sample low-contrast and medical test images
│   └── preview.png         # Application screenshot
├── src/
│   ├── enhancement.py      # Core image processing and histogram calculation functions
│   └── main.py             # Tkinter GUI and Matplotlib 2x2 visualization
├── pyproject.toml
└── README.md
```

## Code Overview

- **`src/enhancement.py`:** Contains standalone image processing functions:
  - `fetch_image(path)`: Validates the file path and loads the image in uint8 grayscale format.
  - `calculate_histogram(img)`: Computes a 256-bin intensity histogram.
  - `normal_equalizer(img)`: Applies global histogram equalization.
  - `clahe_equalizer(img, clip_limit=2.0, tile_size=8)`: Applies CLAHE with configurable clip limit and grid size.
  - `median_equalization(img, ksize=3)`: Applies median filtering followed by global equalization.
  - `median_clahe_equalizer(img, ksize=3, clip_limit=2.0, tile_size=8)`: Combines median denoising with CLAHE.
- **`src/main.py`:** Implements the `EqualizationGUI` class, handling user interactions, algorithm switching, live `2x2` canvas updates, and saving output images.

### Example Usage (Core Module)

```python
from src.enhancement import fetch_image, median_clahe_equalizer

img = fetch_image("assets/images/x-ray.png")
enhanced_img, enhanced_hist = median_clahe_equalizer(img, ksize=3, clip_limit=2.0, tile_size=8)
```

## Setup & How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mahmoudamoamen/histogram-equalization-studio.git
   cd histogram-equalization-studio
   ```

2. **Install dependencies:**
   ```bash
   pip install opencv-python numpy matplotlib
   ```
   *(Or using `uv`: `uv sync`)*

3. **Run the application:**
   ```bash
   python src/main.py
   ```
   *(Or using `uv`: `uv run src/main.py`)*

## How to Use the GUI

1. Click **Open Image...** and select any `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, or `.webp` file (or pick a sample from `assets/images/`).
2. Choose an enhancement method from the **Equalization Algorithm** dropdown menu.
3. Inspect the original vs. enhanced image alongside their histograms in the `2x2` view.
4. Click **Save Processed Image...** to export the enhanced result.
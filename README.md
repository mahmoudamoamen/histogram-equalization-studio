# Histogram Equalization Studio

A simple Python desktop application built as a practical project for a **Digital Image Processing** course. It focuses on improving local contrast in low-contrast and medical images without amplifying noise, using OpenCV, Matplotlib, and Tkinter.

## Preview

![Histogram Equalization Studio Preview](assets/preview.png)

## Techniques Implemented

- **Global Histogram Equalization:** Redistributes pixel intensities across the full dynamic range.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Enhances local contrast in small regions while limiting noise amplification.
- **Median + Global Equalization:** Applies median filtering prior to global equalization to suppress salt-and-pepper noise.
- **Median + CLAHE:** Combines median noise reduction with adaptive local contrast enhancement.

## Features

- Simple and interactive Tkinter GUI with live `2x2` side-by-side comparison (Original vs. Enhanced image and their intensity histograms).
- Load any standard image format (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.webp`).
- Includes sample low-contrast and medical test images inside `assets/images/`.
- Export and save processed images directly from the interface.

## Project Structure

```text
histogram-equalization-studio/
├── assets/
│   ├── images/             # Sample test images
│   └── preview.png         # Application screenshot
├── src/
│   ├── equalization.py     # Core image processing and histogram functions
│   └── GUI.py              # Tkinter user interface and Matplotlib visualization
├── pyproject.toml
└── README.md
```

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/histogram-equalization-studio.git
   cd histogram-equalization-studio
   ```

2. **Install dependencies:**
   ```bash
   pip install opencv-python numpy matplotlib
   ```
   *(Or using `uv`: `uv sync`)*

3. **Run the application:**
   ```bash
   python src/GUI.py
   ```
   *(Or using `uv`: `uv run src/GUI.py`)*
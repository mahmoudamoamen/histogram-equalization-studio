from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

# Replace `equalizer` with the name of your original Python file
from equalization import clahe_equalizer, image_fetch, median_equalization, normal_equalizer


class EqualizationGUI:
    def __init__(self, root: tk.Tk, default_image_path: str = "src/photos/rush_hour.jpg") -> None:
        self.root = root
        self.root.title("Histogram Equalization Studio")
        self.root.geometry("1200x760")
        self.root.minsize(960, 620)

        self.original_img: np.ndarray | None = None
        self.original_hist: np.ndarray | None = None
        self.current_modified_img: np.ndarray | None = None
        self.current_path: Path | None = None

        self.algorithm_var = tk.StringVar(value="CLAHE")
        self.view_mode_var = tk.StringVar(value="2x2 Detail + Histograms")
        self.status_var = tk.StringVar(value="Ready.")

        self._build_layout()
        self._load_initial_image(Path(default_image_path))

    def _build_layout(self) -> None:
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        controls = ttk.LabelFrame(main_frame, text="Controls", padding=12)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        ttk.Button(controls, text="Open Image...", command=self.on_open_image).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(controls, text="Save Processed Image...", command=self.on_save_image).pack(fill=tk.X, pady=(0, 14))

        ttk.Label(controls, text="Equalization Algorithm:").pack(anchor=tk.W)
        algo_combo = ttk.Combobox(
            controls,
            textvariable=self.algorithm_var,
            values=["Normal Equalization", "CLAHE", "Median + Equalization"],
            state="readonly",
        )
        algo_combo.pack(fill=tk.X, pady=(2, 14))
        algo_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_view())

        ttk.Label(controls, text="Display Layout:").pack(anchor=tk.W)
        view_combo = ttk.Combobox(
            controls,
            textvariable=self.view_mode_var,
            values=["2x2 Detail + Histograms", "Compare All (1x4)"],
            state="readonly",
        )
        view_combo.pack(fill=tk.X, pady=(2, 14))
        view_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_view())

        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.figure = Figure(figsize=(9.5, 6.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 4))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _load_initial_image(self, path: Path) -> None:
        try:
            self._load_image_from_path(path)
        except Exception:
            self.status_var.set("Default image not found. Click 'Open Image...' to select a photo.")
            self._render_empty_canvas()

    def _load_image_from_path(self, path: Path) -> None:
        img = image_fetch(path)
        self.original_img = img
        self.original_hist = cv.calcHist(images=[img], channels=[0], mask=None, histSize=[256], ranges=[0, 256])
        self.current_path = path.resolve()
        self.status_var.set(f"Loaded: {self.current_path.name}")
        self.update_view()

    def on_open_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return
        try:
            self._load_image_from_path(Path(file_path))
        except Exception as exc:
            messagebox.showerror("Error Loading Image", str(exc))

    def on_save_image(self) -> None:
        if self.current_modified_img is None:
            messagebox.showinfo("Nothing to Save", "Load an image first.")
            return

        default_name = (
            f"{self.current_path.stem}_{self.algorithm_var.get().lower().replace(' ', '_')}.png"
            if self.current_path
            else "equalized.png"
        )
        out_path = filedialog.asksaveasfilename(
            title="Save Processed Image",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg *.jpeg"), ("All Files", "*.*")],
        )
        if not out_path:
            return

        if cv.imwrite(out_path, self.current_modified_img):
            self.status_var.set(f"Saved: {Path(out_path).name}")
        else:
            messagebox.showerror("Save Failed", f"Could not write image to {out_path}")

    def _run_selected_algorithm(self) -> tuple[np.ndarray, np.ndarray, str]:
        assert self.original_img is not None
        algo = self.algorithm_var.get()

        if algo == "Normal Equalization":
            mod_img, mod_hist = normal_equalizer(img=self.original_img)
            return mod_img, mod_hist, "Equalized image"

        if algo == "Median + Equalization":
            mod_img, mod_hist = median_equalization(img=self.original_img)
            return mod_img, mod_hist, "Medain equalized image"

        mod_img, mod_hist = clahe_equalizer(img=self.original_img)
        return mod_img, mod_hist, "CLAHE image"

    def _render_empty_canvas(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, "Open an image to view results", ha="center", va="center", fontsize=12)
        ax.axis("off")
        self.canvas.draw_idle()

    def update_view(self) -> None:
        if self.original_img is None or self.original_hist is None:
            self._render_empty_canvas()
            return

        mod_img, mod_hist, title = self._run_selected_algorithm()
        self.current_modified_img = mod_img
        self.figure.clear()

        if self.view_mode_var.get() == "Compare All (1x4)":
            eq_img, _ = normal_equalizer(img=self.original_img)
            clahe_img, _ = clahe_equalizer(img=self.original_img)
            med_img, _ = median_equalization(img=self.original_img)

            panels = [
                (self.original_img, "Original"),
                (eq_img, "noraml equalizer"),
                (clahe_img, "CLAHE"),
                (med_img, "median"),
            ]
            axes = self.figure.subplots(1, 4)
            for ax, (img_data, label) in zip(axes, panels):
                ax.imshow(img_data, cmap="gray", vmin=0, vmax=255)
                ax.set_title(label)
                ax.axis("off")
        else:
            axes = self.figure.subplots(2, 2)
            axes[0, 0].imshow(self.original_img, cmap="gray", vmin=0, vmax=255)
            axes[0, 0].set_title("Original image")
            axes[0, 0].axis("off")

            axes[1, 0].plot(self.original_hist)
            axes[1, 0].set_title("Original Histogram")

            axes[0, 1].imshow(mod_img, cmap="gray", vmin=0, vmax=255)
            axes[0, 1].set_title(title)
            axes[0, 1].axis("off")

            axes[1, 1].plot(mod_hist)
            axes[1, 1].set_title(title)

        self.figure.tight_layout()
        self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = EqualizationGUI(root, default_image_path="src/photos/rush_hour.jpg")
    root.mainloop()
import numpy as np
from pathlib import Path
import cv2 as cv
import matplotlib
import matplotlib.pyplot as plt

try:
    matplotlib.use("TkAgg")
except:
    pass

def image_fetch(path:str| Path) -> np.ndarray:
    """
    A function that takes a photo relative | absolute path and return a photo in unit8 OpenCV image

    path: targeted photo path
    """
    resolved_path = Path(path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Image not found: {resolved_path}")
    if resolved_path.is_dir():
        raise IsADirectoryError(f"Expected a file, got a directory: {resolved_path}")

    img = cv.imread(str(resolved_path), cv.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to decode image (unsupported or corrupt file): {resolved_path}")

    return img


def image_show(original_img_hist: tuple[np.ndarray, np.ndarray],
    modified_img_hist: tuple[np.ndarray, np.ndarray], modified_title: str = "Modified Image") -> None:
   
    """
        A visulaization function used to visualized the origianl photo and its histogram beside the new
        equalized photo and its new histogram

            origianl_img_hist: tuple --> a tuple takes the original image at the first position and original histogram at
                the second position

            equalized_img_hist: tuple --> a tuple takes the modified image at the first position and modified histogram at
                the second position
    """

    _, ax = plt.subplots(2,2, figsize=(12, 7))
    ax[0,0].imshow(original_img_hist[0], cmap = "gray", vmin=0, vmax=255)
    ax[0,0].set_title("Original image")
    ax[0,0].axis("off")
    ax[1,0].plot(original_img_hist[1])
    ax[1,0].set_title("Original Histogram")

    ax[0,1].imshow(modified_img_hist[0], cmap = "gray", vmin=0, vmax=255)
    ax[0,1].set_title(f"{modified_title}")
    ax[0,1].axis("off")
    ax[1,1].plot(modified_img_hist[1])
    ax[1,1].set_title(f"{modified_title}")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, wspace=0.03)
    plt.tight_layout()
    plt.show()


def normal_equalizer(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  
    """
    A function that takes the original image in unit8 format and return an equalized image using OpenCV equalizedHist, and 
    the new equalized histogram

    img: uni8 --> targeted image that want to apply equalization on
    """
    equalized_img = cv.equalizeHist(img)
    equalized_hist = cv.calcHist([equalized_img],channels= [0],mask= None,histSize= [256], ranges= [0, 256])
    return equalized_img, equalized_hist


def clahe_equalizer(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    A function that takes the original image in unit8 format and return an CLAHE equalized image using OpenCV createCLAHE, and 
    the new equalized histogram

    img: uni8 --> targeted image that want to apply equalization on
    """
    CLAHE = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    CLAHE_img= CLAHE.apply(img)
    CLAHE_hist = cv.calcHist(images=[CLAHE_img],channels= [0], mask = None, histSize= [256], ranges= [0, 256])
    return CLAHE_img, CLAHE_hist


def median_equalization(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    A function that takes the original image in unit8 format then apply the following:
        First: apply median bluring.
        Second: apply image equalization.
        Output: equalized image and equalized histogram

    img: uni8 --> targeted image that want to apply equalization on
    """
    median_filter_img = cv.medianBlur(img, ksize=5)
    equalized_median_img = cv.equalizeHist(median_filter_img)
    equalized_median_hist = cv.calcHist([equalized_median_img],
                                         channels= [0], mask= None, 
                                         histSize= [256], ranges= [0, 256])
    
    return equalized_median_img, equalized_median_hist


def compare_algorithms(origainl_img, equalized_img, clahe_image, median_image) -> None:
    """
    A function that is used to display 3 equalized images versions in addition to the origainl one 

    Paramters:
        original_img --> original image before any processing
        equalized_img --> a modified image using image equalization
        clahe_ima --> a modified image using CLAHE equalization technique
        medain_image --> a modified image using median filter then image equalization
    """
    _, ax = plt.subplots(1,4, figsize = (12,7))
    ax[0].imshow(origainl_img, cmap= "gray")
    ax[0].set_title("Original")
    ax[0].axis("off")

    ax[1].imshow(equalized_img, cmap= "gray")
    ax[1].set_title("noraml equalizer")
    ax[1].axis("off")

    ax[2].imshow(clahe_image, cmap= "gray")
    ax[2].set_title("CLAHE")
    ax[2].axis("off")

    ax[3].imshow(median_image, cmap= "gray")
    ax[3].set_title("median")
    ax[3].axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    img = image_fetch("src/photos/rush_hour.jpg")
    img_hist = cv.calcHist(images=[img], channels=[0], mask= None, histSize= [256], ranges= [0, 256])
   
    equalized_image, equalized_hist = normal_equalizer(img= img)

    clahe_img, clahe_hist = clahe_equalizer(img= img)
    
    medain_img, median_hist =  median_equalization(img= img)
   
   
    image_show(
        original_img_hist= (img, img_hist),
        modified_img_hist= (equalized_image, equalized_hist), modified_title= "Equalized image"
    )

    image_show(
            original_img_hist= (img, img_hist),
            modified_img_hist= (clahe_img, clahe_hist), modified_title= "CLAHE image"
        )

    image_show(
            original_img_hist= (img, img_hist),
            modified_img_hist= (medain_img, median_hist), modified_title= "Medain equalized image"
        )

    compare_algorithms(img, equalized_image, clahe_img, medain_img)


    
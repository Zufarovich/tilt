import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt


def _as_float_image(img):
    return np.asarray(img).astype(np.float64)


def _img_to_gray(image):
    if image.ndim == 3 and image.shape[2] == 3:
        return image[:, :, 0] * 0.299 + image[:, :, 1] * 0.587 + image[:, :, 2] * 0.114
    return image


def imfilter(image, kernel):
    if image.ndim == 3:
        out = np.zeros_like(image, dtype=np.float64)
        for c in range(image.shape[2]):
            out[:, :, c] = ndimage.correlate(image[:, :, c], kernel, mode='reflect')
        return out
    return ndimage.correlate(image, kernel, mode='reflect')


def gaussian_blur(image, sigma) -> np.ndarray:
    if image.ndim == 3:
        return ndimage.gaussian_filter(image, sigma=(sigma, sigma, 0))
    return ndimage.gaussian_filter(image, sigma=sigma)


def imresize(image, dst_shape):
    src_shape = image.shape[:2]
    zoom_y = dst_shape[0] / src_shape[0]
    zoom_x = dst_shape[1] / src_shape[1]
    work = image.astype(np.float64)
    sigma = [max(0.0, (1.0 / z - 1.0) / 2.0) if z < 1.0 else 0.0 for z in (zoom_y, zoom_x)]
    if any(s > 0 for s in sigma):
        full_sigma = sigma if image.ndim == 2 else sigma + [0.0]
        work = ndimage.gaussian_filter(work, sigma=full_sigma)
    zoom = (zoom_y, zoom_x) if image.ndim == 2 else (zoom_y, zoom_x, 1.0)
    out = ndimage.zoom(work, zoom, order=3)
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        out = np.asarray(out).round().clip(info.min, info.max).astype(image.dtype)
    return out


def showimage(img, figure_no=1):
    if plt is None:
        return
    plt.figure(figure_no)
    plt.imshow(img, cmap='gray' if img.ndim == 2 else None)
    plt.axis('off')
    plt.show()

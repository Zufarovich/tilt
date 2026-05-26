"""Projective warp and point transformation utilities."""

import numpy as np
from scipy import ndimage


def _projective_warp(image, tfm_matrix, output_shape, UData, VData, XData, YData, order=1):
    dst_rows, dst_cols = output_shape
    x_coords = np.linspace(XData[0], XData[1], dst_cols)
    y_coords = np.linspace(YData[0], YData[1], dst_rows)
    Xg, Yg = np.meshgrid(x_coords, y_coords)
    ones = np.ones_like(Xg)
    pts = np.stack([Xg.ravel(), Yg.ravel(), ones.ravel()], axis=0)
    src = tfm_matrix @ pts
    src /= src[2:3, :]
    u = src[0, :].reshape(output_shape)
    v = src[1, :].reshape(output_shape)
    rows, cols = image.shape[:2]
    u_idx = (u - UData[0]) / (UData[1] - UData[0]) * (cols - 1)
    v_idx = (v - VData[0]) / (VData[1] - VData[0]) * (rows - 1)
    if image.ndim == 3:
        warped = np.zeros((dst_rows, dst_cols, image.shape[2]), dtype=np.float64)
        for c in range(image.shape[2]):
            warped[:, :, c] = ndimage.map_coordinates(
                image[:, :, c], [v_idx, u_idx], order=order, mode='constant', cval=0.0
            )
        return warped
    return ndimage.map_coordinates(image, [v_idx, u_idx], order=order, mode='constant', cval=0.0)


def transform_point(input_pt, tfm_matrix):
    arr = np.asarray(input_pt, dtype=np.float64)
    was_row = arr.ndim == 1 and arr.shape[0] == 2
    if arr.ndim == 1:
        arr = arr.reshape(2, 1)
    pts = np.vstack([arr, np.ones((1, arr.shape[1]))])
    out = tfm_matrix @ pts
    out /= out[2:3, :]
    result = out[:2, :]
    if was_row:
        return result.ravel()
    return result

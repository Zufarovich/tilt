from pathlib import Path

import numpy as np
from numpy.linalg import norm
from scipy.linalg import svd

from imageio import imwrite as _imwrite

from .geometry import constraints, jacobi, para2tfm, tfm2para, compute_homography, fixed_corner_nullspace
from .solver import inner_IALM_constraints, inner_IALM_nullspace
from .utils import _as_float_image, _img_to_gray, gaussian_blur, imfilter, imresize, showimage
from .warp import _projective_warp, transform_point


import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_KERNEL_DU = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 8.0
_KERNEL_DV = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64) / 8.0


def _to_display(img):
    arr = np.clip(img, 0, 255).astype(np.uint8)
    return arr, ('gray' if arr.ndim == 2 else None)


def _save_summary_figure(path, original, initial_points, aligned_focus, aligned_full):
    """Save a 3-panel overview: the original image with the selected ROI box,
    the aligned focus window, and the fully aligned image."""
    orig, orig_cmap = _to_display(original)
    focus, focus_cmap = _to_display(aligned_focus)
    full, full_cmap = _to_display(aligned_full)
    pts = np.asarray(initial_points, dtype=np.float64)
    x0, x1 = pts[0].min() - 1.0, pts[0].max() - 1.0
    y0, y1 = pts[1].min() - 1.0, pts[1].max() - 1.0
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(orig, cmap=orig_cmap)
    axes[0].add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                         edgecolor='red', facecolor='none', linewidth=2))
    axes[0].set_title('input + ROI')
    axes[1].imshow(focus, cmap=focus_cmap)
    axes[1].set_title('aligned ROI')
    axes[2].imshow(full, cmap=full_cmap)
    axes[2].set_title('aligned full')
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def tilt_kernel(input_image, mode, center, focus_size, initial_tfm_matrix, para):
    if input_image.ndim == 3 and input_image.shape[2] == 3:
        input_image = _img_to_gray(input_image)
    input_image = _as_float_image(input_image)
    center = np.floor(center).astype(np.float64)
    focus_size = np.floor(focus_size).astype(int)
    outer_tol = para.get('outer_tol', 5e-5)
    outer_max_iter = para.get('outer_max_iter', 50)
    inner_para = {
        'tol': para.get('inner_tol', 1e-7),
        'c': para.get('inner_c', 1),
        'mu': para.get('inner_mu', None),
        'display_period': para.get('inner_display_period', 100),
        'max_iter': para.get('inner_max_iter', np.inf),
    }
    display_result = para.get('display_result', 1)
    image_size = input_image.shape
    image_center = np.floor(center).astype(np.float64)
    focus_center = np.array([np.floor((1 + focus_size[1]) / 2), np.floor((1 + focus_size[0]) / 2)], dtype=np.float64)
    UData = np.array([1 - image_center[0], image_size[1] - image_center[0]], dtype=np.float64)
    VData = np.array([1 - image_center[1], image_size[0] - image_center[1]], dtype=np.float64)
    XData = np.array([1 - focus_center[0], focus_size[1] - focus_center[0]], dtype=np.float64)
    YData = np.array([1 - focus_center[1], focus_size[0] - focus_center[1]], dtype=np.float64)
    A_scale = 1.0
    input_du = imfilter(input_image, _KERNEL_DU)
    input_dv = imfilter(input_image, _KERNEL_DV)
    tfm_matrix = initial_tfm_matrix.copy()
    Dotau = _projective_warp(input_image, tfm_matrix, tuple(focus_size), UData, VData, XData, YData, order=1)
    initial_image = Dotau.copy()
    du = _projective_warp(input_du, tfm_matrix, tuple(focus_size), UData, VData, XData, YData, order=1)
    dv = _projective_warp(input_dv, tfm_matrix, tuple(focus_size), UData, VData, XData, YData, order=1)
    Dotau_norm = norm(Dotau, 'fro')
    if not np.isfinite(Dotau_norm) or Dotau_norm < 1e-12:
        # Initial transform maps the focus window entirely off-image (all black):
        # normalization would divide by zero. Bail out as a degenerate solution.
        zeros = np.zeros_like(Dotau)
        return zeros, zeros, zeros, np.inf, tfm_matrix, 1, UData, VData, XData, YData, A_scale
    du = du / Dotau_norm - (np.sum(Dotau * du) / Dotau_norm ** 3) * Dotau
    dv = dv / Dotau_norm - (np.sum(Dotau * dv) / Dotau_norm ** 3) * Dotau
    A_scale = Dotau_norm
    Dotau = Dotau / Dotau_norm
    tau = tfm2para(tfm_matrix, XData, YData, mode)
    J = jacobi(du, dv, XData, YData, tau, mode)
    mode_l = mode.lower()
    if mode_l == 'homography':
        N = fixed_corner_nullspace(XData, YData)
        S = None
    else:
        N = None
        S = constraints(tau, XData, YData, mode)
    outer_round = 0
    pre_f = 0.0
    while True:
        outer_round += 1
        if mode_l == 'homography':
            A, E, delta_tau, f, error_sign = inner_IALM_nullspace(Dotau, J, N, inner_para)
        else:
            A, E, delta_tau, f, error_sign = inner_IALM_constraints(Dotau, J, S, inner_para)
        if error_sign == 1:
            return Dotau, A, E, f, tfm_matrix, error_sign, UData, VData, XData, YData, A_scale
        tau = tau + delta_tau
        tfm_matrix = para2tfm(tau, XData, YData, mode)
        Dotau = _projective_warp(input_image, tfm_matrix, tuple(focus_size), UData, VData, XData, YData, order=1)
        if outer_round >= outer_max_iter or abs(f - pre_f) < outer_tol:
            break
        pre_f = f
        du = _projective_warp(input_du, tfm_matrix, tuple(focus_size), UData, VData, XData, YData, order=1)
        dv = _projective_warp(input_dv, tfm_matrix, tuple(focus_size), UData, VData, XData, YData, order=1)
        Dotau_norm = norm(Dotau, 'fro')
        if not np.isfinite(Dotau_norm) or Dotau_norm < 1e-12:
            # Warp collapsed to all-black: normalization would divide by zero.
            return Dotau, A, E, f, tfm_matrix, 1, UData, VData, XData, YData, A_scale
        du = du / Dotau_norm - (np.sum(Dotau * du) / Dotau_norm ** 3) * Dotau
        dv = dv / Dotau_norm - (np.sum(Dotau * dv) / Dotau_norm ** 3) * Dotau
        A_scale = Dotau_norm
        Dotau = Dotau / Dotau_norm
        J = jacobi(du, dv, XData, YData, tau, mode)
        if mode_l != 'homography':
            S = constraints(tau, XData, YData, mode)
    if display_result == 1 and plt is not None:
        showimage(initial_image, figure_no=100)
    return Dotau, A, E, f, tfm_matrix, 0, UData, VData, XData, YData, A_scale


def parse_inputs(input_image, mode, initial_points, **kwargs):
    args = {
        'input_image': np.asarray(input_image, dtype=np.float64),
        'mode': mode,
        'initial_points': np.asarray(initial_points, dtype=np.float64),
        'initial_tfm_matrix': np.eye(3, dtype=np.float64),
        'outer_tol': 1e-4,
        'outer_max_iter': 50,
        'outer_display_period': 1,
        'inner_tol': 1e-4,
        'inner_c': 1,
        'inner_mu': None,
        'inner_display_period': 100,
        'inner_max_iter': np.inf,
        'blur': 1,
        'pyramid': 1,
        'branch': 1,
        'focus_threshold': 50,
        'outer_tol_step': 10,
        'blur_kernel_size_k': 2,
        'blur_kernel_sigma_k': 1,
        'pyramid_max_level': 2,
        'branch_max_iter': 10,
        'branch_accuracy': 5,
        'display_result': 1,
        'focus_size': None,
        'save_path': None,
    }
    mode_lower = mode.lower()
    if mode_lower == 'affine':
        args['branch_max_rotation'] = np.pi / 9
        args['branch_max_skew'] = 0.7
    else:
        args['branch_max_rotation'] = np.pi / 6
        args['branch_max_skew'] = 1.0
    for key, value in kwargs.items():
        k = key.lower()
        if k in ['outer_tol', 'outer_maxiter', 'outer_display', 'inner_tol', 'inner_mu', 'inner_display', 'inner_maxiter', 'inner_c', 'blur', 'pyramid', 'branch', 'focus_thre', 'outer_tol_step', 'blur_sigma', 'blur_neighbor', 'pyramid_maxlevel', 'branch_maxiter', 'branch_accuracy', 'no_translation', 'initial_matrix', 'display_inter', 'initial_points', 'focus_size', 'save_path', 'branch_max_rotation', 'branch_max_skew']:
            if k == 'outer_display':
                args['outer_display_period'] = value
            elif k == 'outer_maxiter':
                args['outer_max_iter'] = value
            elif k == 'inner_display':
                args['inner_display_period'] = value
            elif k == 'inner_maxiter':
                args['inner_max_iter'] = value
            elif k == 'branch_maxiter':
                args['branch_max_iter'] = value
            elif k == 'blur_sigma':
                args['blur_kernel_sigma_k'] = value
            elif k == 'blur_neighbor':
                args['blur_kernel_size_k'] = value
            elif k == 'pyramid_maxlevel':
                args['pyramid_max_level'] = value
            elif k == 'focus_thre':
                args['focus_threshold'] = value
            elif k == 'initial_matrix':
                args['initial_tfm_matrix'] = np.asarray(value, dtype=np.float64)
            elif k == 'display_inter':
                args['display_result'] = value
            elif k == 'initial_points':
                args['initial_points'] = np.asarray(value, dtype=np.float64)
            elif k == 'focus_size':
                args['focus_size'] = np.floor(np.asarray(value, dtype=np.float64)).astype(int)
            elif k == 'save_path':
                args['save_path'] = Path(value) if value is not None else None
            else:
                args[k] = value
    pts = args['initial_points']
    if pts.shape[1] == 2:
        args['initial_points'] = np.floor(pts)
        args['focus_size'] = np.array([pts[1, 1] - pts[1, 0] + 1, pts[0, 1] - pts[0, 0] + 1], dtype=int)
        args['center'] = np.floor(np.mean(pts, axis=1))
    elif pts.shape[1] == 4:
        args['center'] = np.floor(np.mean(pts, axis=1))
        pt_mean = pts - args['center'][:, None]
        if args['focus_size'] is None:
            fs = np.mean(np.abs(pt_mean), axis=1) * 2
            args['focus_size'] = np.floor([fs[1], fs[0]]).astype(int)
        focus_center = np.floor((1 + args['focus_size'][::-1]) / 2)
        XData = np.array([1 - focus_center[0], args['focus_size'][1] - focus_center[0]], dtype=np.float64)
        YData = np.array([1 - focus_center[1], args['focus_size'][0] - focus_center[1]], dtype=np.float64)
        X = np.vstack([XData[[0, 1, 1, 0]], YData[[0, 0, 1, 1]]])
        args['initial_tfm_matrix'] = compute_homography(X, np.floor(pt_mean))
    else:
        raise ValueError('initial_points must be shape (2,2) or (2,4)')
    if mode_lower == 'homography':
        args['initial_tfm_matrix'] = np.eye(3, dtype=np.float64)
        args['branch'] = 0
    return args


def TILT(input_image, mode, initial_points, **kwargs):
    args = parse_inputs(input_image, mode, initial_points, **kwargs)
    original_args = args.copy()
    initial_points = args['initial_points']
    expand_rate = 0.8
    left_bound = int(np.ceil(max(initial_points[0, 0] - expand_rate * (initial_points[0, 1] - initial_points[0, 0]), 1)))
    right_bound = int(np.floor(min(initial_points[0, 1] + expand_rate * (initial_points[0, 1] - initial_points[0, 0]), args['input_image'].shape[1])))
    top_bound = int(np.ceil(max(initial_points[1, 0] - expand_rate * (initial_points[1, 1] - initial_points[1, 0]), 1)))
    bottom_bound = int(np.floor(min(initial_points[1, 1] + expand_rate * (initial_points[1, 1] - initial_points[1, 0]), args['input_image'].shape[0])))
    new_image = args['input_image'][top_bound - 1:bottom_bound, left_bound - 1:right_bound].copy()
    args['input_image'] = new_image.astype(np.uint8)
    args['center'] = np.asarray(args['center'], dtype=np.float64).ravel()
    args['center'] = args['center'] + np.array([1 - left_bound, 1 - top_bound], dtype=np.float64)
    pre_scale_matrix = np.eye(3, dtype=np.float64)
    min_length = np.min(original_args['focus_size'])
    if min_length > 200:
        s = min_length / 200.0
        dst_pt_size = np.round(np.array(new_image.shape[:2], dtype=np.float64) / s).astype(int)
        args['input_image'] = imresize(args['input_image'], tuple(dst_pt_size))
        pre_scale_matrix = np.diag([s, s, 1.0])
    initial_tfm_matrix = np.linalg.inv(pre_scale_matrix) @ args['initial_tfm_matrix'] @ pre_scale_matrix
    args['initial_tfm_matrix'] = initial_tfm_matrix
    args['focus_size'] = np.round(args['focus_size'] / pre_scale_matrix[0, 0]).astype(int)
    args['center'] = args['center'] / pre_scale_matrix[0, 0]
    parent_path = args['save_path']
    if parent_path is not None and not parent_path.exists():
        parent_path.mkdir(parents=True, exist_ok=True)
    if args['branch'] == 1:
        total_scale = int(np.floor(np.log2(np.min(args['focus_size']) / args['focus_threshold'])))
        downsample_matrix = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        scale_matrix = np.linalg.matrix_power(downsample_matrix, total_scale)
        if args['blur']:
            input_image = gaussian_blur(args['input_image'], args['blur_kernel_sigma_k'] * 2 ** total_scale)
        else:
            input_image = args['input_image']
        if total_scale > 0:
            factor = 0.5 ** total_scale
            dst_rows = max(1, round(input_image.shape[0] * factor))
            dst_cols = max(1, round(input_image.shape[1] * factor))
            input_image = imresize(input_image, (dst_rows, dst_cols))
        if input_image.ndim == 3:
            input_image = _img_to_gray(input_image)
        input_image = _as_float_image(input_image)
        initial_tfm_matrix = scale_matrix @ args['initial_tfm_matrix'] @ np.linalg.inv(scale_matrix)
        center = np.floor(transform_point(args['center'], scale_matrix))
        focus_size = np.floor(args['focus_size'] / 2 ** total_scale).astype(int)
        f_branch = np.zeros((3, 2 * args['branch_accuracy'] + 1), dtype=np.float64)
        Dotau_branch = [[None] * (2 * args['branch_accuracy'] + 1) for _ in range(3)]
        result_tfm_matrix = [[None] * (2 * args['branch_accuracy'] + 1) for _ in range(3)]
        if mode.lower() == 'euclidean':
            max_rotation = args['branch_max_rotation']
            level = 1
            candidate_matrix = [[None] * (2 * args['branch_accuracy'] + 1) for _ in range(1)]
            for i in range(2 * args['branch_accuracy'] + 1):
                theta = -max_rotation + i * max_rotation / args['branch_accuracy']
                mat = np.eye(3, dtype=np.float64)
                mat[0:2, 0:2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
                candidate_matrix[0][i] = mat
        else:
            max_rotation = args['branch_max_rotation']
            max_skew = args['branch_max_skew']
            level = 3
            candidate_matrix = [[None] * (2 * args['branch_accuracy'] + 1) for _ in range(3)]
            for i in range(2 * args['branch_accuracy'] + 1):
                theta = -max_rotation + i * max_rotation / args['branch_accuracy']
                mat_rot = np.eye(3, dtype=np.float64)
                mat_rot[0:2, 0:2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
                mat_skew1 = np.eye(3, dtype=np.float64)
                mat_skew1[0, 1] = -max_skew + i * max_skew / args['branch_accuracy']
                mat_skew2 = np.eye(3, dtype=np.float64)
                mat_skew2[1, 0] = -max_skew + i * max_skew / args['branch_accuracy']
                candidate_matrix[0][i] = mat_rot
                candidate_matrix[1][i] = mat_skew1
                candidate_matrix[2][i] = mat_skew2
        gap = 5
        BLACK_MATRIX = np.zeros((focus_size[0] * level + gap * (level - 1), focus_size[1] * (2 * args['branch_accuracy'] + 1) + gap * 2 * args['branch_accuracy']), dtype=np.float64)
        normal_outer_max_iter = args['outer_max_iter']
        normal_display_inter = args['display_result']
        args['outer_max_iter'] = 1
        args['display_result'] = 0
        for i in range(level):
            for j in range(2 * args['branch_accuracy'] + 1):
                tfm_matrix = np.linalg.inv(candidate_matrix[i][j] @ np.linalg.inv(initial_tfm_matrix))
                image_center = np.floor(center)
                focus_center = np.array([np.floor((1 + focus_size[1]) / 2), np.floor((1 + focus_size[0]) / 2)], dtype=np.float64)
                UData = np.array([1 - image_center[0], input_image.shape[1] - image_center[0]], dtype=np.float64)
                VData = np.array([1 - image_center[1], input_image.shape[0] - image_center[1]], dtype=np.float64)
                XData = np.array([1 - focus_center[0], focus_size[1] - focus_center[0]], dtype=np.float64)
                YData = np.array([1 - focus_center[1], focus_size[0] - focus_center[1]], dtype=np.float64)
                Dotau = _projective_warp(input_image, tfm_matrix, tuple(focus_size), UData, VData, XData, YData, order=1)
                Dotau = Dotau / norm(Dotau, 'fro')
                f = np.sum(svd(Dotau, compute_uv=False))
                start_row = (focus_size[0] + gap) * i
                start_col = (focus_size[1] + gap) * j
                BLACK_MATRIX[start_row:start_row + focus_size[0], start_col:start_col + focus_size[1]] = Dotau
                f_branch[i, j] = f
                Dotau_branch[i][j] = Dotau
                result_tfm_matrix[i][j] = tfm_matrix
            index = int(np.argmin(f_branch[i, :]))
            initial_tfm_matrix = result_tfm_matrix[i][index]
        initial_tfm_matrix = np.linalg.inv(scale_matrix) @ initial_tfm_matrix @ scale_matrix
        if normal_display_inter == 1 and plt is not None:
            showimage(BLACK_MATRIX, figure_no=98)
        args['outer_max_iter'] = normal_outer_max_iter
        args['display_result'] = normal_display_inter
    if args['pyramid'] == 1:
        downsample_matrix = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        total_scale = int(np.ceil(max(np.log2(np.min(args['focus_size']) / args['focus_threshold']), 0.0)))
        for scale in range(total_scale, -1, -1):
            if total_scale - scale >= args['pyramid_max_level']:
                break
            if args['blur'] == 1 and scale != 0:
                input_image = gaussian_blur(args['input_image'], args['blur_kernel_sigma_k'] * 2 ** scale)
            else:
                input_image = args['input_image']
            scale_matrix = np.linalg.matrix_power(downsample_matrix, scale)
            if scale > 0:
                factor = 0.5 ** scale
                dst_rows = max(1, round(input_image.shape[0] * factor))
                dst_cols = max(1, round(input_image.shape[1] * factor))
                input_image = imresize(input_image, (dst_rows, dst_cols))
            tfm_matrix = scale_matrix @ initial_tfm_matrix @ np.linalg.inv(scale_matrix)
            center = np.floor(transform_point(args['center'], scale_matrix))
            focus_size = np.floor(args['focus_size'] / 2 ** scale).astype(int)
            args['save_path'] = parent_path / f'pyramid{scale}' if parent_path is not None else None
            args['figure_no'] = 100 + total_scale - scale + 1
            Dotau, A, E, f, tfm_matrix, error_sign, UData, VData, XData, YData, A_scale = tilt_kernel(
                input_image, args['mode'], center, focus_size, tfm_matrix, args
            )
            initial_tfm_matrix = np.linalg.inv(scale_matrix) @ tfm_matrix @ scale_matrix
            args['outer_tol'] *= args['outer_tol_step']
        tfm_matrix = initial_tfm_matrix
    else:
        if args['blur'] == 1:
            img_size = np.array(args['input_image'].shape[:2], dtype=np.float64)
            input_image = gaussian_blur(args['input_image'], args['blur_kernel_sigma_k'] * np.max(img_size) / 50.0)
        else:
            input_image = args['input_image']
        args['figure_no'] = 101
        args['save_path'] = parent_path / 'pyramid0' if parent_path is not None else None
        Dotau, A, E, f, tfm_matrix, error_sign, UData, VData, XData, YData, A_scale = tilt_kernel(
            input_image, args['mode'], args['center'], args['focus_size'], args['initial_tfm_matrix'], args
        )
    args = original_args
    tfm_matrix = pre_scale_matrix @ tfm_matrix @ np.linalg.inv(pre_scale_matrix)
    focus_size = args['focus_size']
    image_size = np.array(args['input_image'].shape[:2], dtype=np.float64)
    image_center = args['center']
    focus_center = np.array([np.floor((1 + args['focus_size'][1]) / 2), np.floor((1 + args['focus_size'][0]) / 2)], dtype=np.float64)
    UData = np.array([1 - image_center[0], image_size[1] - image_center[0]], dtype=np.float64)
    VData = np.array([1 - image_center[1], image_size[0] - image_center[1]], dtype=np.float64)
    XData = np.array([1 - focus_center[0], args['focus_size'][1] - focus_center[0]], dtype=np.float64)
    YData = np.array([1 - focus_center[1], args['focus_size'][0] - focus_center[1]], dtype=np.float64)
    if args['display_result'] == 1 and plt is not None:
        input_img = args['input_image']
        if input_img.ndim == 2:
            input_img = np.stack([input_img] * 3, axis=2)
        showimage(input_img, figure_no=99)
    if parent_path is not None:
        parent_path.mkdir(parents=True, exist_ok=True)
        np.savetxt(parent_path / 'transform.txt', tfm_matrix, fmt='%.10g')
        Dotau_write = _projective_warp(args['input_image'], tfm_matrix, tuple(focus_size), UData, VData, XData, YData, order=1)
        Dotau_full = _projective_warp(args['input_image'], tfm_matrix, args['input_image'].shape[:2], UData, VData, UData, VData, order=1)
        if _imwrite is not None:
            _imwrite(parent_path / 'input_image.jpg', np.clip(args['input_image'], 0, 255).astype(np.uint8))
            _imwrite(parent_path / 'Dotau_color.jpg', np.clip(Dotau_write, 0, 255).astype(np.uint8))
            _imwrite(parent_path / 'Dotau_full.jpg', np.clip(Dotau_full, 0, 255).astype(np.uint8))
        if plt is not None and mpatches is not None:
            _save_summary_figure(parent_path / 'summary.png', args['input_image'],
                                 args['initial_points'], Dotau_write, Dotau_full)
    return Dotau, A, E, f, tfm_matrix, focus_size, error_sign, UData, VData, XData, YData, A_scale

import numpy as np
from numpy.linalg import norm


def compute_homography(X, U):
    X = np.asarray(X, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        A[2 * i, :] = [0, 0, 0, -X[0, i], -X[1, i], -1, U[1, i] * X[0, i], U[1, i] * X[1, i]]
        b[2 * i] = -U[1, i]
        A[2 * i + 1, :] = [X[0, i], X[1, i], 1, 0, 0, 0, -U[0, i] * X[0, i], -U[0, i] * X[1, i]]
        b[2 * i + 1] = U[0, i]
    solution = np.linalg.solve(A, b)
    H = np.append(solution, 1.0).reshape(3, 3)
    return H


def tfm2para(tfm_matrix, XData, YData, mode):
    mode = mode.lower()
    tfm_matrix = np.asarray(tfm_matrix, dtype=np.float64)
    if mode == 'euclidean':
        theta = np.arccos(tfm_matrix[0, 0])
        if tfm_matrix[1, 0] < 0:
            theta = -theta
        return np.array([theta], dtype=np.float64)
    if mode == 'affine':
        tau = np.zeros(4, dtype=np.float64)
        tau[0:2] = tfm_matrix[0, 0:2]
        tau[2:4] = tfm_matrix[1, 0:2]
        return tau
    if mode == 'homography':
        H = tfm_matrix / tfm_matrix[2, 2]
        return np.array([H[0, 0], H[0, 1], H[0, 2],
                         H[1, 0], H[1, 1], H[1, 2],
                         H[2, 0], H[2, 1]], dtype=np.float64)
    raise ValueError(f'Unsupported mode: {mode}')


def para2tfm(tau, XData, YData, mode):
    mode = mode.lower()
    tfm_matrix = np.eye(3, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    if mode == 'euclidean':
        theta = tau[0]
        tfm_matrix[0:2, 0:2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        return tfm_matrix
    if mode == 'affine':
        tfm_matrix[0, 0:2] = tau[0:2]
        tfm_matrix[1, 0:2] = tau[2:4]
        return tfm_matrix
    if mode == 'homography':
        H = np.eye(3, dtype=np.float64)
        H[0, 0], H[0, 1], H[0, 2] = tau[0], tau[1], tau[2]
        H[1, 0], H[1, 1], H[1, 2] = tau[3], tau[4], tau[5]
        H[2, 0], H[2, 1] = tau[6], tau[7]
        return H
    raise ValueError(f'Unsupported mode: {mode}')


def constraints(tau, XData, YData, mode):
    mode = mode.lower()
    tau = np.asarray(tau, dtype=np.float64)
    if mode == 'euclidean':
        return np.zeros((2, 1), dtype=np.float64)
    if mode == 'affine':
        S = np.zeros((2, 4), dtype=np.float64)
        vec1 = np.array([tau[0], tau[2]], dtype=np.float64)
        vec2 = np.array([tau[1], tau[3]], dtype=np.float64)
        V = np.sqrt(norm(vec1) ** 2 * norm(vec2) ** 2 - (vec1 @ vec2) ** 2)
        S[0, 0] = (tau[0] * norm(vec2) ** 2 - (vec1 @ vec2) * tau[1]) / V
        S[0, 1] = (tau[1] * norm(vec1) ** 2 - (vec1 @ vec2) * tau[0]) / V
        S[0, 2] = (tau[2] * norm(vec2) ** 2 - (vec1 @ vec2) * tau[3]) / V
        S[0, 3] = (tau[3] * norm(vec1) ** 2 - (vec1 @ vec2) * tau[2]) / V
        S[1, 0] = 2 * tau[0]
        S[1, 1] = -2 * tau[1]
        S[1, 2] = 2 * tau[2]
        S[1, 3] = -2 * tau[3]
        return S
    raise ValueError(f'Unsupported mode: {mode}')


def _dIdH(du, dv, X0, Y0, H):
    """dI/d(H entries) for the 8-parameter homography, columns ordered
    [H11,H12,H13,H21,H22,H23,H31,H32]."""
    m, n = du.shape
    N1 = H[0, 0] * X0 + H[0, 1] * Y0 + H[0, 2]
    N2 = H[1, 0] * X0 + H[1, 1] * Y0 + H[1, 2]
    Nd = H[2, 0] * X0 + H[2, 1] * Y0 + 1.0
    dIdH = np.zeros((m, n, 8), dtype=np.float64)
    dIdH[:, :, 0] = du * X0 / Nd
    dIdH[:, :, 1] = du * Y0 / Nd
    dIdH[:, :, 2] = du / Nd
    dIdH[:, :, 3] = dv * X0 / Nd
    dIdH[:, :, 4] = dv * Y0 / Nd
    dIdH[:, :, 5] = dv / Nd
    dIdH[:, :, 6] = du * (-N1 / Nd ** 2 * X0) + dv * (-N2 / Nd ** 2 * X0)
    dIdH[:, :, 7] = du * (-N1 / Nd ** 2 * Y0) + dv * (-N2 / Nd ** 2 * Y0)
    return dIdH


def jacobi(du, dv, XData, YData, tau, mode):
    mode = mode.lower()
    m, n = du.shape
    X0, Y0 = np.meshgrid(
        np.arange(XData[0], XData[1] + 1, dtype=np.float64),
        np.arange(YData[0], YData[1] + 1, dtype=np.float64),
    )
    if mode == 'euclidean':
        J = np.zeros((m, n, 1), dtype=np.float64)
        J[:, :, 0] = du * (-X0 * np.sin(tau[0]) - Y0 * np.cos(tau[0])) + dv * (X0 * np.cos(tau[0]) - Y0 * np.sin(tau[0]))
        return J
    if mode == 'affine':
        J = np.zeros((m, n, 4), dtype=np.float64)
        J[:, :, 0] = X0 * du
        J[:, :, 1] = Y0 * du
        J[:, :, 2] = X0 * dv
        J[:, :, 3] = Y0 * dv
        return J
    if mode == 'homography':
        H = para2tfm(tau, XData, YData, mode)
        return _dIdH(du, dv, X0, Y0, H)
    raise ValueError(f'Unsupported mode: {mode}')


def fixed_corner_constraint_matrix(XData, YData):
    """A_fixed (4x8): pins the two diagonal corners (XData[0],YData[0]) and
    (XData[1],YData[1]) tau = [H11,H12,H13,H21,H22,H23,H31,H32]. 
    Constraint is A_fixed @ tau = c with c = [x1, y1, x2, y2]."""
    x1, y1 = float(XData[0]), float(YData[0])
    x2, y2 = float(XData[1]), float(YData[1])
    A = np.zeros((4, 8), dtype=np.float64)
    A[0] = [x1, y1, 1.0, 0, 0, 0, -x1 * x1, -x1 * y1]
    A[1] = [0, 0, 0, x1, y1, 1.0, -x1 * y1, -y1 * y1]
    A[2] = [x2, y2, 1.0, 0, 0, 0, -x2 * x2, -x2 * y2]
    A[3] = [0, 0, 0, x2, y2, 1.0, -x2 * y2, -y2 * y2]
    return A


def fixed_corner_nullspace(XData, YData):
    A = fixed_corner_constraint_matrix(XData, YData)
    row_norms = np.linalg.norm(A, axis=1, keepdims=True)
    A_n = A / row_norms
    _, S, Vt = np.linalg.svd(A_n)
    rank = int(np.sum(S > 1e-9))
    assert rank == 4, f"A_fixed rank={rank}, expected 4 (pinned corners collinear/coincident?)"
    return Vt[rank:].T

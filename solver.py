import numpy as np
from numpy.linalg import norm
from scipy.linalg import pinv, svd


def inner_IALM_constraints(Dotau, J, S_J, inner_para):
    try:
        tol = inner_para.get('tol', 1e-7) or 1e-7
        c = inner_para.get('c', 1.0) or 1.0
        mu = inner_para.get('mu') or 1.25 / norm(Dotau, 2)
        display_period = inner_para.get('display_period', 100) or 100
        max_iter = inner_para.get('max_iter', np.inf) or np.inf
        m, n = Dotau.shape
        E = np.zeros((m, n), dtype=np.float64)
        A = np.zeros((m, n), dtype=np.float64)
        p = J.shape[2]
        delta_tau = np.zeros((p,), dtype=np.float64)
        J_vec = J.reshape(m * n, p)
        Jo = J_vec.copy()
        J_vec = np.vstack([J_vec, S_J])
        pinv_J_vec = pinv(J_vec)
        inner_round = 0
        rho = 1.25
        lambda_val = c / np.sqrt(m)
        Y_1 = Dotau.copy()
        norm_two = np.linalg.norm(Y_1, 2)
        norm_inf = np.max(np.abs(Y_1)) / lambda_val
        dual_norm = max(norm_two, norm_inf)
        Y_1 = Y_1 / dual_norm
        Y_2 = np.zeros((S_J.shape[0],), dtype=np.float64)
        d_norm = norm(Dotau, 'fro')
        first_f = np.sum(svd(Dotau, compute_uv=False))
    except Exception:
        return Dotau, np.zeros_like(Dotau), np.zeros(J.shape[2], dtype=np.float64), np.inf, 1

    while True:
        try:
            inner_round += 1
            temp_0 = Dotau + (Jo @ delta_tau).reshape(m, n) + Y_1 / mu
            temp_1 = temp_0 - E
            U, s, Vt = svd(temp_1, full_matrices=False)
            s_thresh = np.maximum(s - 1.0 / mu, 0.0)
            A = U @ np.diag(s_thresh) @ Vt
            temp_2 = temp_0 - A
            E = np.sign(temp_2) * np.maximum(np.abs(temp_2) - lambda_val / mu, 0.0)
            f = np.sum(s_thresh) + lambda_val * np.sum(np.abs(E))
            temp_3 = A + E - Dotau - Y_1 / mu
            temp_3 = temp_3.reshape(m * n)
            temp_3 = np.concatenate([temp_3, -Y_2 / mu])
            delta_tau = pinv_J_vec @ temp_3
            derivative_Y_1 = Dotau - A - E + (Jo @ delta_tau).reshape(m, n)
            derivative_Y_2 = S_J @ delta_tau
            Y_1 = Y_1 + derivative_Y_1 * mu
            Y_2 = Y_2 + derivative_Y_2 * mu
        except Exception:
            return Dotau, np.zeros_like(Dotau), np.zeros(p, dtype=np.float64), first_f, 1

        if f < first_f / 3.0:
            # trivial solution detected
            return Dotau, np.zeros_like(Dotau), np.zeros(p, dtype=np.float64), first_f, 1

        stop_criterion = np.sqrt(norm(derivative_Y_1, 'fro') ** 2 + norm(derivative_Y_2, 2) ** 2) / d_norm
        if stop_criterion < tol or inner_round > max_iter:
            break

        if display_period and inner_round % display_period == 0:
            pass
        mu *= rho

    return A, E, delta_tau, f, 0


def inner_IALM_nullspace(Dotau, J, N, inner_para):
    try:
        tol = inner_para.get('tol', 1e-7) or 1e-7
        c = inner_para.get('c', 1.0) or 1.0
        mu = inner_para.get('mu') or 1.25 / norm(Dotau, 2)
        max_iter = inner_para.get('max_iter', np.inf) or np.inf
        m, n = Dotau.shape
        E = np.zeros((m, n), dtype=np.float64)
        A = np.zeros((m, n), dtype=np.float64)
        p = J.shape[2]
        delta_tau = np.zeros((p,), dtype=np.float64)
        Jo = J.reshape(m * n, p)
        JN = Jo @ N
        pinv_JN = pinv(JN)
        inner_round = 0
        rho = 1.25
        lambda_val = c / np.sqrt(m)
        Y_1 = Dotau.copy()
        norm_two = np.linalg.norm(Y_1, 2)
        norm_inf = np.max(np.abs(Y_1)) / lambda_val
        dual_norm = max(norm_two, norm_inf)
        Y_1 = Y_1 / dual_norm
        d_norm = norm(Dotau, 'fro')
        first_f = np.sum(svd(Dotau, compute_uv=False))
    except Exception:
        return Dotau, np.zeros_like(Dotau), np.zeros(J.shape[2], dtype=np.float64), np.inf, 1

    while True:
        try:
            inner_round += 1
            temp_0 = Dotau + (Jo @ delta_tau).reshape(m, n) + Y_1 / mu
            temp_1 = temp_0 - E
            U, s, Vt = svd(temp_1, full_matrices=False)
            s_thresh = np.maximum(s - 1.0 / mu, 0.0)
            A = U @ np.diag(s_thresh) @ Vt
            temp_2 = temp_0 - A
            E = np.sign(temp_2) * np.maximum(np.abs(temp_2) - lambda_val / mu, 0.0)
            f = np.sum(s_thresh) + lambda_val * np.sum(np.abs(E))
            b_k = (A + E - Dotau - Y_1 / mu).reshape(m * n)
            alpha = pinv_JN @ b_k
            delta_tau = N @ alpha
            derivative_Y_1 = Dotau - A - E + (Jo @ delta_tau).reshape(m, n)
            Y_1 = Y_1 + derivative_Y_1 * mu
        except Exception:
            return Dotau, np.zeros_like(Dotau), np.zeros(p, dtype=np.float64), first_f, 1

        if f < first_f / 3.0:
            return Dotau, np.zeros_like(Dotau), np.zeros(p, dtype=np.float64), first_f, 1

        stop_criterion = norm(derivative_Y_1, 'fro') / d_norm
        if stop_criterion < tol or inner_round > max_iter:
            break
        mu *= rho

    return A, E, delta_tau, f, 0

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  5 10:52:57 2025

@author: leothan
"""

import numpy as np

def lbfgs_pure(
    f, function_name, method_name, x0,
    grad_tol=1e-6, pos_tol=1e-6, egy_tol=1e-6,
    numbcycles=300,
    m_memory=8,
    curvature_eta=1e-8,     # accept pair if y^T s > eta * ||y|| ||s||
    use_line_search=True,  # default = no line search (unit step)
    c1=1e-4, tau=0.5, max_ls=20,  # (if you set use_line_search=True) Armijo BT
):
    """
    Pure L-BFGS:
      p_k = - B_k g_k        (two-loop)
      x_{k+1} = x_k + alpha_k p_k
      Optional Armijo backtracking if use_line_search=True.
    Assumes f.functionvalue(x) -> {'value': float, 'grad': np.ndarray}
    """

    # ---------- L-BFGS helpers ----------
    class LBFGSState:
        __slots__ = ("S", "Y")
        def __init__(self): self.S, self.Y = [], []

    def lbfgs_apply(B, g):
        """Compute r = B_k * g via two-loop (approx inverse-Hessian times vector)."""
        if not B.S:
            return g.copy()  # H0 = I
        S, Y = B.S, B.Y
        q = g.copy()
        alpha = []
        rho = []
        # backward
        for s, y in zip(reversed(S), reversed(Y)):
            rhi = 1.0 / (np.dot(y, s) + 1e-30)
            rho.append(rhi)
            ai = rhi * np.dot(s, q)
            alpha.append(ai)
            q = q - ai * y
        # initial scaling H0 = gamma * I
        yL, sL = Y[-1], S[-1]
        yy = np.dot(yL, yL) + 1e-30
        sy = np.dot(sL, yL)
        gamma = sy / yy
        if not np.isfinite(gamma) or gamma <= 1e-12:
            gamma = 1.0
        r = gamma * q
        # forward
        for s, y, rhi, ai in zip(S, Y, reversed(rho), reversed(alpha)):
            bi = rhi * np.dot(y, r)
            r = r + s * (ai - bi)
        return r

    def lbfgs_update(B, s, y, eta=curvature_eta, m=m_memory):
        sy = float(np.dot(s, y))
        if sy <= max(1e-10, eta * np.linalg.norm(s) * np.linalg.norm(y)):
            return False
        B.S.append(s.copy()); B.Y.append(y.copy())
        if len(B.S) > m:
            B.S.pop(0); B.Y.pop(0)
        return True

    # ---------- init ----------
    x = np.array(x0, dtype=float)
    r = f.functionvalue(x)
    E, g = float(r['value']), np.array(r['grad'], dtype=float)

    POS = [x.copy()]
    Energy = [E]
    FORCE = [-g.copy()]           # keep same fields your stats expect
    VEL = []                      # not used here, but returned for parity
    pos_errs, egy_errs = [], []
    grad_norms = [float(np.linalg.norm(g))]
    converged = False

    B = LBFGSState()
    i = 0

    # ---------- main loop ----------
    while i < numbcycles:
        i += 1

        # direction
        p = -lbfgs_apply(B, g)     # ≈ -B_k ∇f(x_k)

        # step length
        alpha = 1.0
        if use_line_search:
            gdotp = float(np.dot(g, p))
            # simple Armijo backtracking (sufficient decrease)
            a = alpha
            for _ in range(max_ls):
                x_try = x + a * p
                r_try = f.functionvalue(x_try)
                E_try = float(r_try['value'])
                if E_try <= E + c1 * a * gdotp:
                    alpha = a; break
                a *= tau
            else:
                # fallback if all fail
                alpha = a

        # step
        s = alpha * p
        x_new = x + s
        r_new = f.functionvalue(x_new)
        E_new, g_new = float(r_new['value']), np.array(r_new['grad'], dtype=float)
        y = g_new - g

        # update stats
        POS.append(x_new.copy())
        Energy.append(E_new)
        FORCE.append(-g_new.copy())
        VEL.append(s.copy())                 # store step as "velocity" for parity
        pos_errs.append(float(np.linalg.norm(s)))
        egy_errs.append(float(abs(E_new - E)))
        grad_norms.append(float(np.linalg.norm(g_new)))

        # convergence
        if (pos_errs[-1] < pos_tol) and (egy_errs[-1] < egy_tol) and (np.linalg.norm(g_new) < grad_tol):
            converged = True
            break

        # update L-BFGS memory
        lbfgs_update(B, s, y)

        # next iterate
        x, E, g = x_new, E_new, g_new

    # ---------- results ----------
    return {
        'InitialPoint':x0,
        'Energy': Energy,
        'Energy error': egy_errs,
        'Position': POS,
        'Position error': pos_errs,
        'Gradient': -np.array(FORCE, dtype=float),     # match your shape
        'Gradient norm': grad_norms,
        'Force': FORCE,
        'Force norm': [float(np.linalg.norm(F)) for F in FORCE],
        'speed': [float(np.linalg.norm(v)) for v in VEL],
        'coeff_v': [], 'coeff_f': [],
        'kappa_path': [], 'kappa_vel': [],
        'x': POS[-1],
        'steps': len(Energy),
        'converged': converged,
        'lbfgs_pairs': len(B.S),
        'used_inverse': True,
        'method_name': method_name,
        'function_name': function_name,
    }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  5 09:28:04 2025

@author: leothan
"""

import numpy as np

def se_euler_WLBFGS(
    f, function_name, method_name, x0,
    grad_tol=1e-6, pos_tol=1e-6, egy_tol=1e-6,
    numbcycles=300,
    eps=1e-12,
    # --- new knobs for the switch/L-BFGS ---
    use_lbfgs=True,
    min_pairs=5,
    m_memory=8,
    grad_switch_ratio=1e-2,   # switch when ||g|| <= grad_switch_ratio * ||g0||
    curvature_eta=1e-8,       # y^T s > eta * ||y||*||s||
):
    """
    Form-2 (your original): v_{k+1} = coeff_v * v_k + coeff_f * (direction)
    where 'direction' starts as FORCE (=-grad) and later switches to
    p_i = -B_i grad (L-BFGS inverse-Hessian scaling).
    """

    # ---------- L-BFGS helpers (inverse-Hessian apply via two-loop) ----------
    class LBFGSState:
        __slots__ = ("S", "Y")
        def __init__(self): self.S, self.Y = [], []

    def lbfgs_apply(B, g):
        """Return B_k * g (approx inverse-Hessian times vector)."""
        if not B.S:
            return g  # start with identity
        S, Y = B.S, B.Y
        q = g.copy()
        alphas = []
        rhos = []
        for s, y in zip(reversed(S), reversed(Y)):
            rho = 1.0 / (np.dot(y, s) + 1e-30)
            rhos.append(rho)
            a = rho * np.dot(s, q)
            alphas.append(a)
            q = q - a * y
        # initial H0 scaling: gamma = (s^T y)/(y^T y) using the most recent pair
        y_last, s_last = Y[-1], S[-1]
        gamma = float(np.dot(s_last, y_last) / (np.dot(y_last, y_last) + 1e-30))
        r = gamma * q
        # forward loop
        for s, y, rho, a in zip(S, Y, reversed(rhos), reversed(alphas)):
            b = rho * np.dot(y, r)
            r = r + s * (a - b)
        return r

    def lbfgs_update(B, s, y, eta=curvature_eta, m=m_memory):
        """Append (s,y) if curvature test passes; keep last m pairs."""
        sy = float(np.dot(s, y))
        if sy <= eta * (np.linalg.norm(s) * np.linalg.norm(y) + 1e-30):
            return False  # skip bad/flat curvature
        B.S.append(s.copy()); B.Y.append(y.copy())
        if len(B.S) > m:
            B.S.pop(0); B.Y.pop(0)
        return True

    # --- Numerical Curvature Estimator (yours, unchanged) ---
    def directional_curvature(x_k, x_prev, grad_k, grad_prev, v_k, eps=1e-12):
        s_k = x_k - x_prev
        y_k = grad_k - grad_prev
        kappa_path = np.dot(y_k, s_k) / (np.dot(s_k, s_k) + eps)
        kappa_velocity = np.dot(y_k, v_k) / (np.dot(v_k, v_k) + eps)
        return max(kappa_path, 0.0), max(kappa_velocity, 0.0)

    # --- Gamma Modulators (yours, unchanged) ---
    def gamma_vel(kappa_vel, grad, k):
        return kappa_vel + np.linalg.norm(grad)
    def gamma_path(kappa_path, grad, k):
        return kappa_path + np.linalg.norm(grad)

    # ---------------- initial values ----------------
    x0 = np.array(x0, dtype=float)
    r0 = f.functionvalue(x0)
    E0, g0 = r0['value'], r0['grad']
    F0 = -g0

    coeff_v0 = 1.0 / (1.0 + gamma_path(0.0, g0, 0))
    coeff_f0 = 1.0 / (1.0 + gamma_vel(0.0, g0, 0))
    v0 = -g0 * coeff_v0

    POS = [x0]
    Energy = [float(E0)]
    FORCE = [F0]
    VEL = [v0]
    coeff_v_list = [coeff_v0]
    coeff_f_list = [coeff_f0]
    kappa_path_list = [0.0]
    kappa_vel_list  = [0.0]
    pos_error_list, egy_error_list = [], []
    i = 0; k = 0; step = []; converged = False

    # --- L-BFGS state & switch control ---
    B_state = LBFGSState()
    g0_norm = float(np.linalg.norm(g0))
    use_inverse = False  # start in plain (force) mode

    # ---------------- main loop ----------------
    while k < numbcycles:
        k += 1
        step.append(k)

        # Alignment repair (yours)
        aligned = np.dot(VEL[i], FORCE[i]) > 0
        if k >= 2 and (not aligned):
            norm_vel = np.linalg.norm(VEL[i])
            unit_force = FORCE[i] / (np.linalg.norm(FORCE[i]) + 1e-12)
            VEL[i] = norm_vel * unit_force * coeff_v_list[i]

        # ---- position update (your "Nesterov step") ----
        x_i = POS[i]
        x_new = x_i + VEL[i]
        POS.append(np.array(x_new))

        # ---- evaluate f, grad, force ----
        r = f.functionvalue(x_new)
        Ek, gk = r['value'], r['grad']
        F_new = -gk
        Energy.append(float(Ek))
        FORCE.append(F_new)

        # ---- directional curvatures for damping ----
        if i == 0:
            kappa_path, kappa_vel = 1.0, 1.0
        else:
            kappa_path, kappa_vel = directional_curvature(
                x_new, POS[i], gk, -FORCE[i], VEL[i]
            )
        kappa_path_list.append(kappa_path)
        kappa_vel_list.append(kappa_vel)

        # ---- scalar damping coefficients (unchanged) ----
        coeff_v_next = 1.0 / (1.0 + gamma_path(kappa_path, gk, k))
        coeff_f_next = 1.0 / (1.0 + gamma_vel(kappa_vel, gk, k))
        coeff_v_list.append(coeff_v_next)
        coeff_f_list.append(coeff_f_next)

        # ---- decide whether to switch to inverse-Hessian scaling ----
        if use_lbfgs:
            # number of good pairs collected so far
            have_pairs = len(B_state.S)
            if (not use_inverse):
                # switch once we have enough pairs AND gradient small enough
                if have_pairs >= min_pairs:
                    if g0_norm == 0.0:
                        use_inverse = True
                    else:
                        use_inverse = (np.linalg.norm(gk) <= grad_switch_ratio * g0_norm)

            # build the direction: either raw force or preconditioned force
            if use_inverse and have_pairs > 0:
                p_new = -lbfgs_apply(B_state, gk)  # ≈ -B_k ∇f(x)
                # ---- velocity update (only change is we use p_new) ----
                v_new = p_new
                #v_new =  VEL[i] +  p_new
                VEL.append(v_new)
            else:
                p_new = F_new
                # ---- velocity update (only change is we use p_new) ----
                v_new = coeff_v_list[i+1] * VEL[i] + coeff_f_list[i+1] * p_new
                VEL.append(v_new)
        else:
            p_new = F_new
            # ---- velocity update (only change is we use p_new) ----
            v_new = coeff_v_list[i+1] * VEL[i] + coeff_f_list[i+1] * p_new
            VEL.append(v_new)

        # ---- velocity update (only change is we use p_new) ----
        # v_new = coeff_v_list[i+1] * VEL[i] + coeff_f_list[i+1] * p_new
        # VEL.append(v_new)

        # ---- L-BFGS pair update (after step is taken) ----
        if use_lbfgs:
            if i >= 0:
                s_i = POS[i+1] - POS[i]                 # = x_{i+1} - x_i
                y_i = gk - (-FORCE[i])                  # = ∇f_{i+1} - ∇f_i
                lbfgs_update(B_state, s_i, y_i)

        # ---- errors + convergence (yours) ----
        pos_err = float(np.linalg.norm(POS[i+1] - POS[i]))
        egy_err = float(abs(Energy[i+1] - Energy[i]))
        pos_error_list.append(pos_err)
        egy_error_list.append(egy_err)

        if (pos_err < pos_tol) and (egy_err < egy_tol) and (np.linalg.norm(FORCE[-1]) < grad_tol):
            converged = True
            break

        i += 1

    # ---------------- results ----------------
    grad_array = -np.array(FORCE, dtype=float)
    grad_norms = [float(np.linalg.norm(gv)) for gv in grad_array]

    return {
        'InitialPoint':x0,
        'Energy': Energy,
        'Energy error': egy_error_list,
        'Position': POS,
        'Position error': pos_error_list,
        'Gradient': grad_array,
        'Gradient norm': grad_norms,
        'Force': FORCE,
        'Force norm': [float(np.linalg.norm(F)) for F in FORCE],
        'speed': [float(np.linalg.norm(v)) for v in VEL],
        'coeff_v': coeff_v_list,
        'coeff_f': coeff_f_list,
        'kappa_path': kappa_path_list,
        'kappa_vel': kappa_vel_list,
        'x': POS[-1],
        'steps': len(Energy),
        'converged': converged,
        # extras for debugging:
        'lbfgs_pairs': len(B_state.S),
        'used_inverse': use_inverse,
    }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
# from .path_polyfit_min import path_polyfit_min

def se_euler_wfire_dynamics(
    f, function_name, method_name, x0,
    grad_tol=1e-6, pos_tol=1e-6, egy_tol=1e-6,
    numbcycles=300,
    beta_max=1.0,
    beta_p=1.0,
    eps=1e-12,
):
    """
    Form-2: Forward Euler in v with curvature modulation (on v only) + BE in x.
      v_{k+1} = coeff_v * v_k + coeff_f * (F_k + align_k)
      x_{k+1} = x_k + v_{k+1}
    where:
      coeff_v  = 1/(1 + kappa_path_k)
      coeff_f  = 1/(1 + kappa_vel_k)
      align_k  = -β_k ||v_k|| (û_v_k - û_F_k),   β_k = β_max * ((1 - cosθ)/2)^p
    """

    # ---------------- helpers ----------------
    def _safe_unit(u, floor=eps):
        n = float(np.linalg.norm(u))
        if not np.isfinite(n) or n < floor:
            return np.zeros_like(u, dtype=float), 0.0
        return u / n, n

    def _safe_coeff_from_kappa(kappa, kappa_cap=1e6, s_min=1e-3):
        # 1/(1+κ) in (0,1], clipped to avoid denormals
        if not np.isfinite(kappa):
            kappa = 0.0
        g = float(np.clip(kappa, 0.0, kappa_cap))
        s = 1.0 / (1.0 + g)
        return float(np.clip(s, s_min, 1.0))

    def beta_from_angle(vel, force, beta_max=1.0, p=1.0, eps=1e-12):
        uV, nv = _safe_unit(vel, eps)
        uF, nF = _safe_unit(force, eps)
        if nv == 0.0 or nF == 0.0:
            return 0.0, uV, uF, nv, nF  # no reliable alignment
        c = float(np.clip(np.dot(uV, uF), -1.0, 1.0))   # cos(theta)
        phi = ((1.0 - c) * 0.5) ** p                    # in [0,1]
        return beta_max * phi, uV, uF, nv, nF

    def directional_curvature(x_k, x_prev, grad_k, grad_prev, v_k, eps=1e-12):
        # path curvature (secant) and velocity-direction curvature
        s_k = x_k - x_prev
        y_k = grad_k - grad_prev

        ss = float(np.dot(s_k, s_k))
        vv = float(np.dot(v_k, v_k))

        kappa_path = 0.0
        if ss > eps and np.isfinite(ss):
            kappa_path = float(np.dot(y_k, s_k) / (ss + eps))

        kappa_velocity = 0.0
        if vv > eps and np.isfinite(vv):
            kappa_velocity = float(np.dot(y_k, v_k) / (vv + eps))

        return max(kappa_path, 0.0), max(kappa_velocity, 0.0)

    # ---------------- init ----------------
    x0 = np.array(x0, dtype=float)
    r0 = f.functionvalue(x0)
    E0, g0 = r0['value'], r0['grad']
    F0 = -g0

    # step-0 coefficients
    coeff_v0 = _safe_coeff_from_kappa(0.0)  # = 1.0
    coeff_f0 = _safe_coeff_from_kappa(0.0)  # = 1.0 (important: don't start at 0)

    v0 = -g0 * coeff_v0

    POS = [x0]
    Energy = [float(E0)]
    FORCE = [F0]
    VEL = [v0]

    coeff_v_list = [coeff_v0]
    coeff_f_list = [coeff_f0]
    kappa_path_list = [0.0]
    kappa_vel_list  = [0.0]

    pos_error_list = []
    egy_error_list = []

    i = 0
    k = 0
    converged = False

    # ---------------- main loop ----------------
    while k < numbcycles:
        k += 1

        # Bad-step projection (P <= 0): project v onto F direction safely
        if k >= 2 and np.dot(VEL[i], FORCE[i]) <= 0.0:
            uF, nF = _safe_unit(FORCE[i])
            nv = float(np.linalg.norm(VEL[i]))
            if nF == 0.0 or not np.isfinite(nv):
                VEL[i] = np.zeros_like(VEL[i])
            else:
                VEL[i] = nv * uF

        # β from angle & alignment
        beta_k, uV, uF, vel_norm, force_norm = beta_from_angle(
            VEL[i], FORCE[i], beta_max=beta_max, p=beta_p, eps=eps
        )
        align = - beta_k * vel_norm * (uV - uF) if force_norm > 0.0 else 0.0

        # coefficients from previous accepted curvatures
        coeff_v = coeff_v_list[i]     # = 1/(1 + kappa_path_prev)
        coeff_f = coeff_f_list[i]     # = 1/(1 + kappa_vel_prev)

        # velocity update: v-only modulation for inertia; force+align scaled by κ_v
        v_new = coeff_v * VEL[i] + coeff_v * (FORCE[i] + align)
        

        # last-resort finite guard
        if not np.all(np.isfinite(v_new)):
            v_new = coeff_v * VEL[i] + coeff_f * FORCE[i]
            if not np.all(np.isfinite(v_new)):
                v_new = np.zeros_like(VEL[i])

        VEL.append(v_new)

        # position update (BE in x via v_{k+1})
        x_new = POS[i] + VEL[i+1]*0.05
        if not np.all(np.isfinite(x_new)):
            x_new = POS[i]
        POS.append(np.array(x_new, float))

        # evaluate new state
        r = f.functionvalue(x_new)
        Ek, gk = r['value'], r['grad']
        F_new = -gk
        Energy.append(float(Ek))
        FORCE.append(F_new)

        # new curvatures → next-step coefficients
        if i == 0:
            kappa_path, kappa_vel = 1.0, 1.0
        else:
            kappa_path, kappa_vel = directional_curvature(
                x_new, POS[i], gk, -FORCE[i], VEL[i]
            )
        kappa_path_list.append(kappa_path)
        kappa_vel_list.append(kappa_vel)

        coeff_v_next = _safe_coeff_from_kappa(kappa_path)
        coeff_f_next = _safe_coeff_from_kappa(kappa_vel)
        coeff_v_list.append(coeff_v_next)
        coeff_f_list.append(coeff_f_next)

        # errors + convergence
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
    }

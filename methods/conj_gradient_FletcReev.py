#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np

def CG_Fletcher_Reeves(
    f, function_name, method_name, x0,
    grad_tol=1e-6, pos_tol=1e-6, egy_tol=1e-6,
    numbcycles=300,
    grad=None,
    eps=1e-12,
):
    # ---------- init ----------
    x = np.array(x0, dtype=float)
    r = f.functionvalue(x)
    E0 = float(r['value'])
    g0 = np.array(grad, dtype=float) if grad is not None else np.array(r['grad'], dtype=float)
    F0 = -g0

    POS = [x.copy()]
    Energy = [E0]
    FORCE = [F0.copy()]
    DIR = []  # directions d_k

    pos_error_list, egy_error_list = [], []
    grad_norms = [float(np.linalg.norm(g0))]

    converged = False
    i = 0
    k = 0

    # ---------- main loop ----------
    while k < numbcycles:
        k += 1

        # build direction with forces (CG-FR): d_i = F_i + beta * d_{i-1}
        if i == 0:
            d_i = FORCE[i].copy()  # F_0
        else:
            num = float(np.dot(FORCE[i], FORCE[i]))
            den = float(np.dot(FORCE[i-1], FORCE[i-1]))
            beta = 0.0 if den <= eps else (num / den)
            d_i = FORCE[i] + beta * DIR[i-1]
        DIR.append(d_i.copy())

        # take step (alpha=1)
        x_new = POS[i] + d_i*0.1

        # evaluate new state
        r_new = f.functionvalue(x_new)
        E_new = float(r_new['value'])
        g_new = np.array(r_new['grad'], dtype=float)
        F_new = -g_new

        # log new state
        POS.append(x_new.copy())
        Energy.append(E_new)
        FORCE.append(F_new.copy())
        pos_err = float(np.linalg.norm(POS[i+1] - POS[i]))
        egy_err = float(abs(Energy[i+1] - Energy[i]))
        pos_error_list.append(pos_err)
        egy_error_list.append(egy_err)
        grad_norms.append(float(np.linalg.norm(g_new)))

        # convergence
        if (pos_err < pos_tol) and (egy_err < egy_tol) and (np.linalg.norm(g_new) < grad_tol):
            converged = True
            break

        # advance index
        i += 1

    # ---------- results ----------
    return {
        'Energy': Energy,
        'Energy error': egy_error_list,
        'Position': POS,
        'Position error': pos_error_list,
        'Gradient': -np.array(FORCE, dtype=float),     # gradients = -FORCE
        'Gradient norm': grad_norms,
        'Force': FORCE,
        'Force norm': [float(np.linalg.norm(F)) for F in FORCE],
        'Direction_FR': DIR,
        'Direction_FR_norm': [float(np.linalg.norm(d)) for d in DIR],
        'x': POS[-1],
        'steps': len(Energy),
        'converged': converged,
        'method_name': method_name,
        'function_name': function_name,
    }

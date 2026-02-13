#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Newton's Method with Report Integration (Modular)
"""

import os
import numpy as np

#--- Internal Newton step using passed function ---
def _newtons_method(x0, f):
    values = f.functionvalue(x0)
    grad = values["grad"]
    hess = values["hess"]
    hess_damped = hess + 1e-6 * np.eye(hess.shape[0])
    # Solve H dx = grad
    try:
        delta_x = np.linalg.solve(hess_damped, grad)
    except np.linalg.LinAlgError:
        print("[newton] Hessian is singular at this point. Returning without step.")
        return x0  # or optionally x0 - grad * small_step

    return x0 - delta_x

#--- Main Optimization Routine ---
def newtons_method_optimization(
        f, function_name, 
        method_name, 
        x0, 
        error=1e-10, 
        numbcycles=300):
    tol = error
    POS = [x0]
    Energy = [f.functionvalue(x0)['value']]
    GRADIENT = [f.functionvalue(x0)['grad']]
    pos_error_list = []
    egy_error_list = []

    converged = False  # Track if convergence was achieved
    k=0
    for i in range(numbcycles):
        k+=1
        xnew = _newtons_method(x0, f)
        POS.append(xnew)
    
        pos_conv = np.linalg.norm(POS[-1] - POS[-2]) < tol
        pos_error_list.append(abs(POS[-1] - POS[-2]))
    
        energy_new = f.functionvalue(xnew)['value']
        Energy.append(energy_new)
        egy_conv = abs(Energy[-1] - Energy[-2]) < tol
        egy_error_list.append(abs(Energy[-1] - Energy[-2]))
    
        grad_new = f.functionvalue(xnew)['grad']
        GRADIENT.append(grad_new)
        grad_conv = np.linalg.norm(grad_new) < tol
    
        if pos_conv and egy_conv and grad_conv:
            converged = True
            #print(f"[{method_name}] Converged in {i+1} steps on {function_name}")
            break
        x0 = xnew  # Update for next iteration
        #--
        #print(f"Step {i}, x = {xnew}, grad_norm = {np.linalg.norm(grad_new):.3e}")
        #--
    # else:
    #     print(f"[{method_name}] Max steps reached on {function_name} (not converged)")
    
    
    return {
    'Energy': Energy,
    'Energy error': egy_error_list,
    'Position': POS,
    'Position error': pos_error_list,
    'Gradient': GRADIENT,
    'Gradient norm': [np.linalg.norm(g) for g in GRADIENT],
    'x': POS[-1],
    'steps': k,
    'converged': converged
    }


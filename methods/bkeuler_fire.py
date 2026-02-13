#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 10 16:13:39 2025

@author: leothan
"""
import os
import numpy as np
from optimization_report import generate_optimizer_report as REPORT


def Bk_euler_fire(f, function_name, method_name,x0, alpha0=0.1, 
                            t_max=0.3, numbcycles=300,h_min = 0.08,
                             time_step_update=5,
                             grad_tol=1e-6, pos_tol = 1e-6, egy_tol = 1e-6):
    #-------------------------------------------------
    alpha = alpha0
    Nreset = 0
    Np = 0
    h_k = h_min
    #---- Initial Setup -------------------------------------------------
    grad_func = lambda x: np.array(f.functionvalue(x)['grad'])
    
    # x0 setup
    x0 = np.array(x0)
    POS = [x0]
    f0 = f.functionvalue(x0)
    E0 = f0['value']
    g0 = -grad_func(x0)
    #v0 = g0 * h_min
    v0 = np.array([0,0])
    VEL = [v0]
    FORCE = [g0]
    Energy = [E0]
    
    # Initialize logs
    alpha_list = [alpha0]
    h_vals = [h_k]
    pos_error_list = []
    egy_error_list = []
    force_error_list = []
    i = 0  # <-- start at index 2 now
    k = 0
    #----------------------------------------------------------------------
    converged = False # Track if convergence was achieved
    while k < numbcycles:
        k += 1
        #----- FIRE ------------------------------------------------------
        #---- alpha RESET and Half time step setting ---------------------
        if np.dot(VEL[i], FORCE[i]) <= 0:
            h_k = 0.5*h_k
            h_vals.append(h_k)
            VEL[i] = -grad_func(POS[i]) * h_k
            alpha = alpha0  
            alpha_list.append(alpha)
            Np = 0
            Nreset = Nreset + 1
        else:
            Np = Np + 1
            #----- FORCE UNITE VECTOR ------------------------------------
            force_unit = FORCE[i] / np.linalg.norm(FORCE[i])
            #---- FIRE VELOCITY CORRECTION -------------------------------
            VEL[i] = (1 - alpha) * VEL[i] + alpha * np.linalg.norm(
                VEL[i]) * force_unit
            #----- alpha, time step UPGRADE ------------------------------
            if Np > time_step_update:

                h_k = min(1.1 * h_k, t_max)
                h_vals.append(h_k)
                alpha = 0.99 * alpha
                alpha_list.append(alpha)
        #--------------- BACKWARD EULER(2)---------------------------------
        x_j = POS[i]
        #--
        x_new = x_j + VEL[i] * h_k
        POS.append(np.array(x_new))
        #-- NEW GRAD ---------------------------------------------------------
        force_new = -np.array(f.functionvalue(x_new)['grad'])
        FORCE.append(force_new)
        #-- VELOCITY ------------------------------------------------------
        vel_new = VEL[i] + FORCE[i + 1] * h_k
        VEL.append(vel_new)

        #-- NEW ENEGY
        egy_new = f.functionvalue(x_new)['value']
        Energy.append(np.array(egy_new))
        #--
        #print(f"Step {i}, x = {x_new}, h_k = {h_k:.3e}")
        #--- ERRORS ----------------------------------------------------------
        pos_error = np.linalg.norm(POS[i] -POS[i + 1])
        pos_error_list.append(pos_error)
        #--
        egy_error = np.abs(Energy[i] - Energy[i + 1])
        egy_error_list.append(egy_error)
        #--
        force_error = np.linalg.norm(FORCE[i] - FORCE[i + 1])
        force_error_list.append(force_error)
        #---- ERROR coonvergence criteria
        coord_conv = (pos_error < pos_tol)
        energy_conv = (egy_error < egy_tol)
        force_conv =  (np.linalg.norm(FORCE[-1]) < grad_tol)
        #-- CONVERGENCE EVALUATION
        
        if coord_conv and energy_conv and force_conv:
            converged = True
            #print(f"[{method_name}] Converged in {i+1} steps on {function_name}")
            #--
            break
        h_vals.append(h_k)
        i+=1
# ---- Final return regardless of convergence ----
    # if not converged:
    #     print(f"[{method_name}] Max steps reached on {function_name} (not converged)")
        
    return {
    'Energy': Energy,
    'Energy error': egy_error_list,
    'Position': POS,
    'Position error': pos_error_list,
    'Gradient': -np.array(FORCE),
    'Gradient norm': [np.linalg.norm(g) for g in FORCE],
    'alpha': alpha_list,
    'timestep': h_vals,
    'x': POS[-1],
    'steps': len(Energy),
    'converged': converged
    }
   

    
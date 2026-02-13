#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modified Semi-Implicit Euler with Path Curvature Integration
"""
import numpy as np

def se_numerical_curvature(f, function_name, method_name, x0,
                           t_max=0.3, numbcycles=300, 
                           grad_tol=1e-5, pos_tol = 1e-6, egy_tol = 1e-10 ):
    
    # --- Numerical Curvature Estimator ---
    def directional_curvature(x_k, x_prev, grad_k, grad_prev, v_k, eps=1e-12):
        s_k = x_k - x_prev
        y_k = grad_k - grad_prev
        kappa_path = np.dot(y_k, s_k) / (np.dot(s_k, s_k) + eps)
        kappa_velocity = np.dot(y_k, v_k) / (np.dot(v_k, v_k) + eps)
        return max(kappa_path, 0.0), max(kappa_velocity, 0.0)
    

    # --- Gamma Modulator ---
    # def gamma(kappa_vel, grad):
    #     return kappa_vel + np.linalg.norm(grad) + 1
    
    def gamma(kappa_vel, grad):
        return kappa_vel 

    #-------------------------------------------------
    Nreset = 0
    Np = 0
    #---- Initial Setup -------------------------------------------------
    # setup
    x0 = np.array(x0)
    result = f.functionvalue(x0)
    E0, grad_0 = result['value'], result['grad']
    coeff_0 = (1/(1+gamma(0, grad_0)*t_max))*0.1
    #coeff_0=0.0
    v0 = -grad_0 * coeff_0
    F0 = -grad_0
    #--
    POS = [x0]
    pos_error_list = []
    Energy = [E0]
    egy_error_list = []
    VEL = [v0]
    FORCE = [F0]
    coeff_list = [coeff_0]
    kappa_path_list = [0]
    kappa_vel_list = [0]
    #----------------------------------------------------------------------
    i = 0
    k = 0
    #print(f"Step {k}, x = {x0}, coeff = {coeff_0:.3e}, kappa = {kappa:.3e}")
    #----------------------------------------------------------------------
    converged = False
    while k < numbcycles:
        
        #--
        k += 1
        #----- VELOCITY MODULATION---------------------------------------------
        # aligned = np.dot(VEL[i], FORCE[i]) > 0
        # #misaligned = not aligned
        # very_small = np.linalg.norm(VEL[i]) < grad_tol and np.linalg.norm(FORCE[i]) < grad_tol
        
        # if k <2:
        #     pass #<-- If k < 2 we don't change anything
        # elif not aligned:
        #     # Reset direction with damped force
        #     norm_vel = np.linalg.norm(VEL[i])
        #     unit_force = FORCE[i] / (np.linalg.norm(FORCE[i]) + 1e-12)
        #     VEL[i] = norm_vel * unit_force * 0.1
        # elif kappa_vel_list[i] < 0.05:
        #     VEL[i] = 2 * VEL[i]
        # elif very_small:
        #     VEL[i] =  (2/max(kappa_vel_list[i],kappa_path_list[i])**2)*VEL[i]
        # else:
        #     VEL[i] = 1.75 * VEL[i]
        
        #--------------- BACKWARD EULER(2)---------------------------------
        x_i = POS[i]
        #--
        #x_new = x_i + VEL[i]*min(coeff_list[i],t_max)
        
        x_new = x_i + VEL[i] #<--NESTEROV STEP
        POS.append(np.array(x_new))
                
        #print(f"step = {k}, coeff: {coeff_list[i]:.3e}, VEL = {np.linalg.norm(VEL[i]):.3e}")
        #-- ENEGY AND GRADIENT EVALUATION ---------------------------------
        result = f.functionvalue(x_new)
        Ek, grad_k = result['value'], result['grad'] 
        #-- NEW FORCE -------------------------------------------------------
        force_new = -np.array(grad_k)
        FORCE.append(force_new)
        #---
        #-- NEW KAPPA -------------------------------------------------------
        if i == 0:
            kappa_path, kappa_vel = 1.0, 1.0  # seed values
        else:
            kappa_path, kappa_vel = directional_curvature(x_new, POS[i], 
                                    grad_k, -FORCE[i], VEL[i])

        kappa_path_list.append(kappa_path)
        kappa_vel_list.append(kappa_vel)
        #-- NEW MODULATOR 
        coeff = 1/(1+gamma(kappa_vel, grad_k))
        #coeff = max(8e-2, 1 / (1 + gamma(kappa_vel, grad_k)))
        coeff_list.append(coeff)
            
        #-- NEW VELOCITY --------------------------------------------------
        force_num_scale = np.linalg.norm(FORCE[i-1])
        force_den_scale = np.linalg.norm(FORCE[i])
        force_scale = force_num_scale/force_den_scale
        vel_new = coeff*(VEL[i] + FORCE[i + 1]*min(t_max,force_scale))
        VEL.append(vel_new)
        #-- NEW ENEGY
        Energy.append(np.array(Ek))
        #-
        #--- ERRORS ----------------------------------------------------------
        pos_error = np.linalg.norm(POS[i] -POS[i + 1])
        pos_error_list.append(pos_error)
        #--
        egy_error = np.abs(Energy[i] - Energy[i + 1])
        egy_error_list.append(egy_error)
        #---- ERROR coonvergence criteria
        coord_conv = (pos_error < pos_tol)
        energy_conv = (egy_error < egy_tol)
        force_conv =  (np.linalg.norm(FORCE[-1]) < grad_tol)
        #-- CONVERGENCE EVALUATION
        
        if coord_conv and energy_conv and force_conv:
            converged = True
            # print(f"Step {k}, x = {x_new}, coeff = {coeff_list[k]:.3e}")
            # print(f"[{method_name}] Converged in {k} steps on {function_name}")            
            break
        
        
        
        #print(f"Step {k}, x = {x_new}, coeff = {coeff_list[k]:.3e}, kappa = {kappa:.3e}")
        #--
        i += 1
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
    'coeff': coeff_list,
    'kappa_path': kappa_path_list,
    'kappa_vel': kappa_vel_list,    
    'x': POS[-1],
    'steps': len(Energy),
    'converged': converged
    }

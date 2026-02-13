#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
# THIS WILL BE WITH BACKWARD EULER IN THE VELOCITY
# FORWARD EULER IN THE POSITION
# SO I NEED TO FIRST ESTIMATE THE VELOCITY AND THEN MAKE A CORRECTION

def se_euler_dynamics_num_curv(
    f, function_name, method_name, x0,
    grad_tol=1e-6, pos_tol=1e-6, egy_tol=1e-6,
    numbcycles=300,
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

    # --- Numerical Curvature Estimator ---
    def directional_curvature(x_k, x_prev, grad_k, grad_prev, v_k, eps=1e-12):
        s_k = x_k - x_prev
        y_k = grad_k - grad_prev
        #--curvature in path direction
        #kappa_path = np.dot(y_k, s_k) / (np.dot(s_k, s_k) + eps) # LONG BB
        kappa_path = np.dot(y_k, y_k) / (np.dot(y_k, s_k) + eps)  # SHORT BB
        #--curvature in velocity direction
        kappa_velocity = np.dot(y_k, v_k) / (np.dot(v_k, v_k) + eps) # LONG BB
        #kappa_velocity = np.dot(y_k, y_k) / (np.dot(y_k, v_k) + eps)  # SHORT BB
        #
        return max(kappa_path, 0.0), max(kappa_velocity, 0.0)
       
    

    # --- Gamma Modulator ---
    def gamma_vel(kappa_vel, grad,k):
        return kappa_vel + np.linalg.norm(grad)
    
    def gamma_path(kappa_path, grad,k):
        return kappa_path + np.linalg.norm(grad)
    #-------------------------------------------------
    # alpha_p   = 1.0   # shape: α = ((1 - cosθ)/2)^p
    # alpha_gate = 0.0   # set e.g. 0.98 to skip tiny corrections; 0 disables
    # alpha = 0
    
    # def alpha_from_angle(v, F, p=2.0, gate=0.0):
    #     norm_v = np.linalg.norm(v)
    #     uV = v/(norm_v + eps)
    #     #--
    #     norm_F = np.linalg.norm(F)
    #     uF = F/(norm_F + eps)
    #     if norm_v == 0.0 or norm_F == 0.0:
    #         return 0.0, 1.0
    #     c = float(np.clip(np.dot(uV, uF), -1.0, 1.0))  # cosθ
    #     if gate and c > gate:
    #         return 0.0, c
    #     alpha = ((1.0 - c) * 0.5) ** p
    #     return float(np.clip(alpha, 0.0, 1.0))


    # ---------------- initial values ----------------
    x0 = np.array(x0, dtype=float)
    r0 = f.functionvalue(x0)
    E0, g0 = r0['value'], r0['grad']
    F0 = -g0
    #-- 
    
    # Curvature: step-0 coefficient
    coeff_v0 = (1/(1+gamma_path(0, g0,0)))
    coeff_f0 = 1/(1+gamma_vel(0, g0, 0))
    # Initial velocity
    v0 = -g0 * coeff_v0
    #-- Storing parameters
    POS = [x0]
    Energy = [float(E0)]
    FORCE = [F0]
    VEL = [v0]
    #--
    coeff_v_list = [coeff_v0]
    coeff_f_list = [coeff_f0]
    kappa_path_list = [0.0]
    kappa_vel_list  = [0.0]
    #--
    pos_error_list = []
    egy_error_list = []
    #--
    i = 0
    k = 0
    step = []
    converged = False

    # ---------------- main loop ----------------
    while k < numbcycles:
        k += 1

        # Bad-step projection (P <= 0): project v onto F direction safely
        #--
        step.append(k)
        #----- VELOCITY MODULATION---------------------------------------------
        aligned = np.dot(VEL[i], FORCE[i]) > 0
        #misaligned = not aligned
        if k <2:
            pass #<-- If k < 2 we don't change anything
        elif not aligned:
            # Reset direction with damped force
            norm_vel = np.linalg.norm(VEL[i])
            unit_force = FORCE[i] / (np.linalg.norm(FORCE[i]) + 1e-12)
            #VEL[i] = norm_vel * unit_force * coeff_list[i]
            VEL[i] = norm_vel * unit_force * coeff_v_list[i]
        #--------------- BACKWARD EULER(2)---------------------------------
        x_i = POS[i]
        #--
        x_new = x_i + VEL[i]  #<--NESTEROV STEP
        POS.append(np.array(x_new))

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

        #-- Modulator Coefficients ------------------------------------        
        coeff_v_next = 1/(1+gamma_path(kappa_path, gk, k))
        coeff_v_list.append(coeff_v_next)
        #--
        coeff_f_next = 1/(1+gamma_vel(kappa_vel, gk, k))       
        coeff_f_list.append(coeff_f_next)
        # velocity update:
        v_new = coeff_v_list[i+1] * VEL[i] + coeff_f_list[i+1]*FORCE[i+1]
        VEL.append(v_new)
        #-- FIRE CORRECTION---------------------------------------------------
       
               
       
        # else:
        #     # ---- FIRE VELOCITY CORRECTION (realign the fresh velocity) ----
        #     uF = FORCE[i] / (np.linalg.norm(FORCE[i]) + 1e-12)
        #     alpha = alpha_from_angle(v_new, FORCE[i])      # α from (v_new, F_i)
        #     speed = np.linalg.norm(v_new)                  # keep its magnitude
        #     VEL[i+1] = (1.0 - alpha) * v_new + alpha * (speed * uF)
        #     alpha_p = 1 - alpha
        # else:   
        #     alpha = alpha_from_angle(v_new, FORCE[i])   
            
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
    }

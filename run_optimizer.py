#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 10:01:20 2025

@author: leothan
"""
from optimization_report import generate_optimizer_report
import time
import os
#-- FUCTIONS TO WORK WITH -------------------------------
from functions.paraboloid_function import Pbloid_Function
from functions.maytas_funtion import Maytas_Function
from functions.mayyas_function import DoubleWellFunction
from functions.himmelbalu_function import HimmelblauFunction
from functions.spiral_function import SpiralFunction
from functions.Rosenbrock_function import Rosenbrock_Function
# Add more as needed

#from methods.newtons_method import newtons_method_optimization
from methods.SE_euler_dynamics_num_curv import se_euler_dynamics_num_curv
from methods.SE_CG_num_curv import se_cg_num_curv
from methods.bkeuler_fire import Bk_euler_fire
from methods.SE_euler_WLBFGS import se_euler_WLBFGS
from methods.lbfgs_pure import lbfgs_pure
from methods.conj_gradient_FletcReev import CG_Fletcher_Reeves
from methods.SE_euler_dynamics_BB_test import se_euler_dynamics_BB



# Add more as needed

# --- Function registry ---
functions = [
    #("Paraboloid", Pbloid_Function()),
    #("Maytas", Maytas_Function()),
    #("Mayyas", DoubleWellFunction()),
    ("Himmelblau Function", HimmelblauFunction()),
    #("Rosenbrok Function", Rosenbrock_Function())
    #("Spiral Function", SpiralFunction()),
    
]

# --- Method registry ---
methods = [
     #("Newton", newtons_method_optimization),
     #("BkEulerFIRE", Bk_euler_fire), 
     ('SEdynanumCurv',se_euler_dynamics_num_curv),
     #('SEdynaBB', se_euler_dynamics_BB),
     #('SEcgnumCurv',se_cg_num_curv),
     #('SEWLBFGS',se_euler_WLBFGS),
     #('LBFGSpure',lbfgs_pure),
     #('CGfletcherReeves',CG_Fletcher_Reeves)
     ]

# --- Loop over combinations ---
for func_name, f in functions:
    for method_name, method_fn in methods:
        print(f"Running {method_name} on {func_name}")

        # Run optimizer and time it
        start_time = time.time()
        result = method_fn(f, function_name=func_name, method_name=method_name, 
                           x0=[ 1.0, -2.5], numbcycles=1000)
        runtime = time.time() - start_time
        #--
        if result['converged']:
            print(f"convergence achieved in {result['steps']} steps")
            #print(f"Velocity: {result['VEL']}")
            #print(f"The system reset {result['Reset']} times")
            print(f"Final point: {result['x']}")
            print(f"Position errors: {result['Position error']}\n\n")
            print(f"Energy errors: {result['Energy error']}\n\n")
            print(f"Gradient Norm: {result['Gradient norm']}\n\n")
            #print(f"Kappa path {result['kappa_path']}\n\n")
            #print(f"Speed {result['speed']}\n")
            #print(f"Kappa vel: {result['kappa_vel']}\n\n")
        else:
            print(f"[{method_name}] Max steps reached (not converged)")
            #print(f"The system reset {result['Reset']} times")
            #print(f"Velocity: {result['VEL']}")
            print(f"Final point: {result['x']}")
            print(f"Position errors: {result['Position error'][-5:]}\n\n")
            print(f"Energy errors: {result['Energy error'][-5:]}\n\n")
            print(f"Gradient Norm: {result['Gradient norm'][-5:]}\n\n")
           #print(f"Kappa path: {result['kappa_path']}\n\n")
            #print(f"Speed {result['speed']}\n")
            #print(f"Kappa vel: {result['kappa_vel']}\n\n")
        
        input("Press enter to continue")
        # Prepare output path
        report_dir = f"reports/{func_name.lower()}"
        os.makedirs(report_dir, exist_ok=True) 
        
        # Plot File
        plot_file = f"{report_dir}/{method_name.lower()}_trajectory"
        # Plot trajectory
        f.plotter(
            result['x'],
            trajectory=result['Position'],
            filename=plot_file,
            show_plot=True
        )

        # Generate summary and report
        results = [{
            'method': method_name,
            'InitialPoint':str(tuple(result['InitialPoint'])),
            'steps': result['steps'],
            'time': round(runtime, 3),
            'converged': result['converged']
        }]

        generate_optimizer_report(
            results=results,
            plot_path=plot_file + ".png",
            base_name=f"{method_name.lower()}_report",
            output_dir=report_dir,
            func_name=func_name
        )

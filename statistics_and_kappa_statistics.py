#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 15:34:48 2025

@author: leothan
"""

#-- Analysis Modules -----------------------------
import numpy as np
import time
import statistics as stats
from prettytable import PrettyTable 
# --- Function Imports ---
from functions.paraboloid_function import Pbloid_Function
from functions.maytas_funtion import Maytas_Function
from functions.mayyas_function import DoubleWellFunction
from functions.himmelbalu_function import HimmelblauFunction
from functions.Rosenbrock_function import Rosenbrock_Function
from functions.spiral_function import SpiralFunction


# --- Method Imports ---
#from methods.newtons_method import newtons_method_optimization
from methods.SE_euler_dynamics_num_curv import se_euler_dynamics_num_curv
from methods.bkeuler_fire import Bk_euler_fire
from methods.SE_euler_WLBFGS import se_euler_WLBFGS
from methods.lbfgs_pure import lbfgs_pure






# --- Function Registry ---
functions = [
    #("Paraboloid", Pbloid_Function()),
    #("Maytas Function", Maytas_Function()),
    #("Mayyas", DoubleWellFunction()),
    #("Himmelblau Function", HimmelblauFunction()),
    ("Rosenbrok Function", Rosenbrock_Function()),
    #("Spiral Function", SpiralFunction()),
]


# --- Method Registry ---
methods = [
    #("Newton", newtons_method_optimization),
    #("BkEulerFIRE", Bk_euler_fire), 
    ('SEdynanumCurv',se_euler_dynamics_num_curv),
    #('SEWLBFGS',se_euler_WLBFGS),
    ('LBFGSpure',lbfgs_pure),     
]


class Statistics_and_Kappa_statistics:
    
    def __init__(self):
        self.failed_points_by_method = {}

        #--- RANDOM POINTS -------------------------
        for func_name, f in functions:    
            dom = f.dom
            #minima_1 = f.min
            #minima_2 = f.min[1]
            low = dom[0]
            high = dom[1]
            num_points = 100
            random_points = np.random.uniform(low,high,(num_points,2))
        #--
            for method_name, method_fn in methods:
                myTable = PrettyTable(["function", "Method", "percent_conv", 
                                           "avg_steps", "std_stes", "avg_time(sec)", "min_steps", "max_steps"])
                #--
                conv_runs = 0
                test_run = []
                failed_points = []
                time_data = []
                for point in random_points:
                    start_time = time.time()
                    result = method_fn(
                        f,
                        function_name=func_name,
                        method_name=method_name,
                        x0=point,
                        numbcycles=1500
                      )
                    runtime = time.time() - start_time
                    #--CONVERGENCE DATA--------------
                    convergence = result['converged']
                    final_pos = result['x']
                    if convergence:
                        conv_runs+=1
                        #--
                        test_run.append((point,len(result['Position']),runtime))
                    else:
                        failed_points.append(point)
                #--
                num_runs = len(random_points)
                percent_conv = (conv_runs/num_runs)*100
                #---------------------------------------------------
                num_steps = [num_step[1] for num_step  in test_run]
                avg_steps = stats.mean(num_steps)
                std_steps = stats.stdev(num_steps)
                max_steps = max(num_steps)
                min_steps = min(num_steps)
                #--
                for data_point in test_run:
                    if max_steps == data_point[1]:
                        x_max = data_point[0]
                        x_max_steps = data_point[1]
                    if min_steps == data_point[1]:
                        x_min = data_point[0]
                        x_min_steps = data_point[1]
                # #-----------------------------------------------------------
                test_point_run_time = [time_step[2] for time_step in test_run]
                avg_time = stats.mean(test_point_run_time)
                #--------------------------------------------------------------
                
                
                if conv_runs > 1:
                    data = [f"{func_name}",f"{method_name}", percent_conv, f"{avg_steps:.2f}", 
                            f"{std_steps:.2f}",f"{avg_time:.6f}", min_steps, max_steps]
                elif conv_runs == 0:
                    data = [f"{func_name}",f"{method_name}", '-', '-', '-', '-', '-', '-']
                #--
                myTable.add_row(data)
                print(f"Statistical results out of {num_points} random points")
                print( myTable)
                print(f"max Number of steps at:{np.round(x_max, decimals=3)} ({x_max_steps})")
                print(f"min number of stesp at: {np.round(x_min, decimals=3)} ({x_min_steps})")
                #--ATRIBUTES --------------------------------------------------
                self.failed_points_by_method[method_name] = failed_points
            #--- Data Printing ------------------------------------------------

       
    
    
    
        
        
        
    
            
            
            
            
            
            
            
            
    
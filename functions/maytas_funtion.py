#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 25 14:27:00 2025

@author: leothan
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 10 10:51:27 2023

@author: leothan
"""

import numpy as np
import matplotlib as mpl
from mpl_toolkits import mplot3d
import matplotlib.pyplot as plt 
# Activating latex rendering text
plt.rcParams['text.usetex'] = True

class Maytas_Function():
    """
    This Class Evaluates the Spiral Potential Function, and calculates
    the Force in Polar and Cartesian coordinates. T
    
    The object of this class will have as atributes the force values in each 
    coordinate system and the spiral "energy" value.
    
    Also as a way to check the analytical derivatives, numerical derivatives
    have been calculated.
    """
    def __init__(self):
        self.dom = (-10,10)
        self.min = np.array([0,0])
    
    def functionvalue(self,x):
        
        x0 = x[0]
        y0 = x[1]
        #--
        func_value = 0.26*(x0**2 + y0**2) - 0.48*x0*y0
        gradient = np.array([ 0.52*x0 -0.48*y0,0.52*y0 - 0.48*x0])
        hessian = np.array([[0.52,- 0.48],[- 0.48,0.52]])
        #---
        numerator = np.dot(gradient,np.dot(hessian,gradient))
        denominator = (np.linalg.norm(gradient)**2 + 1e-12)
        #---
        curvature = numerator/denominator
        #--
        x_dom = np.array([-10,10])
        y_dom = np.array([-10,10])
        dom_def = (x_dom,y_dom)
        return {
            'value':func_value,
            'grad': gradient,
            'hess': hessian,
            'cur': curvature,
            'dom_def':dom_def
            }
        #-----------------------------------------------------------
        
    def plotter(self,x,filename="plot", show_plot=True, trajectory=None):
        
        #----PLOT LABELS AND TITLES -----------------------------------------
        def axisconfig(fig, ax, xlabel, ylabel, title):
            ax.set_xlabel(xlabel, fontsize=20)
            ax.set_ylabel(ylabel, fontsize=18)
            ax.set_title(title, fontsize=18)
        
        #---Optimization points ---------
        point = x
        z = self.functionvalue(point)['value']
        #--------------------------------
        #----- DOMAIN ----------
        x_dom =  np.linspace(-10.0, 10.0, 150)
        y_dom =  np.linspace(-10.0, 10.0, 150)
        X_dom, Y_dom = np.meshgrid(x_dom,y_dom)
        #-- EVALUATION
        Z = 0.26*(X_dom**2 + Y_dom**2) - 0.48*X_dom*Y_dom
        #-- PLOTING --------------------------
        fig = plt.figure(figsize=(14, 6))
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        if trajectory is not None:
            #--
            trajectory = np.array(trajectory)
            z_vals = np.array([self.functionvalue(p)['value'] for p in trajectory])
            #--
            #--SURFACE PLOT            
            ax1.plot_surface(X_dom, Y_dom, Z, cmap=plt.cm.YlGnBu_r, alpha=0.6)
            ax1.plot3D(trajectory[:, 0], trajectory[:, 1], z_vals, 'k--o', 
                       linewidth=1.5, label='Trajectory')
            #-- SCATTER PLOT
            ax1.scatter(trajectory[0, 0], trajectory[0, 1], z_vals[0], 
                        color='green', s=25, label='Start')
            ax1.scatter(trajectory[-1, 0], trajectory[-1, 1], z_vals[-1], 
                        color='red', s=25, label='End')
            ax1.legend()
        else:
            ax1.scatter(point[0], point[1], z, color='red', s=25, label='Start Point')
        #----------------------------------------------------------------------
        title = 'Paraboloid Optimization Trayectory'
        xlabel = r"$x$"
        ylabel = r"$y$"
        ax1.view_init(elev=30, azim=90.0) 
        axisconfig(fig, ax1, xlabel, ylabel, title)
        #--------- CONTOUR PLOT ----------------------------------------------
        ax2 = fig.add_subplot(1, 2, 2)
        #--
        levels = np.logspace(-1, 2, 10)
        #levels = np.logspace(-1,1,6,base = 10)
        cp = ax2.contour(X_dom, Y_dom, Z,levels = levels)
        #--- Adding color bar to plot
        cb = fig.colorbar(cp, ax=ax2)
        cb.set_label(r"$f(x, y)$", fontsize = 16)
        ax2.set_title(r"Contour Plot Trajectory",fontsize = 18)
        #----- POINTS IN CONRTOUR---------------------------------------------
        if trajectory is not None:
            trajectory = np.array(trajectory)
            ax2.plot(trajectory[:, 0], trajectory[:, 1], 'k--o', 
                     linewidth=1.5, label='Trajectory', zorder=2)
            ax2.scatter(trajectory[0, 0], trajectory[0, 1], color='green', 
                        s=25, label='Start', zorder=5)
            ax2.scatter(trajectory[-1, 0], trajectory[-1, 1], color='red', 
                        s=25, label='End',zorder=5)
            ax2.legend(loc='upper right')
        else:
            ax2.scatter(point[0], point[1], color='red', s=30, label='Start Point')
        #---------------------------------------------------------------------
        plt.tight_layout()
        plt.savefig(filename + ".png", dpi=300, bbox_inches='tight')
        
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        
        return filename

           
        
        




        
        
        
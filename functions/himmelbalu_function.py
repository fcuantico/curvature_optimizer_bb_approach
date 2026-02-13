#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 20:10:55 2025

@author: leothan
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class HimmelblauFunction:
    """
    Himmelblau's function with four known minima, commonly used for optimization benchmarks.
    """
    def __init__(self):
        self.dom = (-6, 6)
        self.min = np.array([3.0, 2.0])  # One of the known global minima

    def functionvalue(self, x):
        x0, y0 = x
        f = (x0**2 + y0 - 11)**2 + (x0 + y0**2 - 7)**2
        
        df_dx = 4*x0*(x0**2 + y0 - 11) + 2*(x0 + y0**2 - 7)
        df_dy = 2*(x0**2 + y0 - 11) + 4*y0*(x0 + y0**2 - 7)
        grad = np.array([df_dx, df_dy])

        # Hessian
        d2f_dx2 = 12*x0**2 + 4*y0 - 42
        d2f_dy2 = 12*y0**2 + 4*x0 - 26
        d2f_dxdy = 4*x0 + 4*y0
        hess = np.array([[d2f_dx2, d2f_dxdy], [d2f_dxdy, d2f_dy2]])

        # Curvature
        numerator = np.dot(grad, np.dot(hess, grad))
        denominator = np.linalg.norm(grad)**2 + 1e-12
        curvature = numerator / denominator

        return {
            'value': f,
            'grad': grad,
            'hess': hess,
            'cur': curvature
        }

    def plotter(self, x, filename="himmelblau_plot", show_plot=True, trajectory=None):
        def axisconfig(fig, ax, xlabel, ylabel, title):
            ax.set_xlabel(xlabel, fontsize=20)
            ax.set_ylabel(ylabel, fontsize=18)
            ax.set_title(title, fontsize=18)

        point = x
        z = self.functionvalue(point)['value']
        x_dom = np.linspace(self.dom[0], self.dom[1], 300)
        y_dom = np.linspace(self.dom[0], self.dom[1], 300)
        X_dom, Y_dom = np.meshgrid(x_dom, y_dom)
        Z = (X_dom**2 + Y_dom - 11)**2 + (X_dom + Y_dom**2 - 7)**2

        fig = plt.figure(figsize=(14, 6))
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        if trajectory is not None:
            trajectory = np.array(trajectory)
            z_vals = np.array([self.functionvalue(p)['value'] for p in trajectory])
            ax1.plot_surface(X_dom, Y_dom, Z, cmap=plt.cm.viridis, alpha=0.7)
            ax1.plot3D(trajectory[:, 0], trajectory[:, 1], z_vals, 'k--o')
            ax1.scatter(trajectory[0, 0], trajectory[0, 1], z_vals[0], color='green', s=25)
            ax1.scatter(trajectory[-1, 0], trajectory[-1, 1], z_vals[-1], color='red', s=25)
            ax1.legend()
        else:
            ax1.plot_surface(X_dom, Y_dom, Z, cmap=plt.cm.viridis, alpha=0.7)
            ax1.scatter(point[0], point[1], z, color='red', s=25)
        axisconfig(fig, ax1, r"$x$", r"$y$", "Himmelblau Function")
        ax1.view_init(elev=30, azim=90)

        ax2 = fig.add_subplot(1, 2, 2)
        cp = ax2.contour(X_dom, Y_dom, Z, levels=np.logspace(-0.5, 3, 30, base=10))
        cb = fig.colorbar(cp, ax=ax2)
        cb.set_label(r"$f(x, y)$", fontsize=16)
        ax2.set_title("Contour Plot", fontsize=18)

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

        plt.tight_layout()
        plt.savefig(filename + ".png", dpi=300, bbox_inches='tight')
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        return filename

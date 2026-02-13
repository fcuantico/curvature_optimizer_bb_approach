#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 19:50:02 2025

@author: leothan
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
plt.rcParams['text.usetex'] = True

class DoubleWellFunction:
    """
    Double-well potential function with two minima and a central barrier (saddle point).
    Used to mimic molecular potential energy surfaces.
    """
    def __init__(self):
        self.dom = (-3, 3)
        self.min = np.array([[-1.0, 0.0], [1.0, 0.0]])  # approximate locations of minima

    def functionvalue(self, x):
        x0 = x[0]
        y0 = x[1]
        # 2D double-well function
        value = (x0**2 - 1)**2 + 0.5 * y0**2
        grad = np.array([4*x0*(x0**2 - 1), y0])
        hess = np.array([
            [12*x0**2 - 4, 0],
            [0, 0.5]
        ])
        # curvature estimation
        numerator = np.dot(grad, np.dot(hess, grad))
        denominator = np.linalg.norm(grad)**2 + 1e-12
        curvature = numerator / denominator
        return {
            'value': value,
            'grad': grad,
            'hess': hess,
            'cur': curvature
        }

    def plotter(self, x, filename="double_well_plot", show_plot=True, trajectory=None):
        def axisconfig(fig, ax, xlabel, ylabel, title):
            ax.set_xlabel(xlabel, fontsize=20)
            ax.set_ylabel(ylabel, fontsize=18)
            ax.set_title(title, fontsize=18)

        point = x
        z = self.functionvalue(point)['value']
        x_dom = np.linspace(-3.0, 3.0, 200)
        y_dom = np.linspace(-3.0, 3.0, 200)
        X_dom, Y_dom = np.meshgrid(x_dom, y_dom)
        Z = (X_dom**2 - 1)**2 + 0.5 * Y_dom**2

        fig = plt.figure(figsize=(14, 6))
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        if trajectory is not None:
            trajectory = np.array(trajectory)
            z_vals = np.array([self.functionvalue(p)['value'] for p in trajectory])
            ax1.plot_surface(X_dom, Y_dom, Z, cmap=plt.cm.viridis, alpha=0.7)
            ax1.plot3D(trajectory[:, 0], trajectory[:, 1], z_vals, 'k--o')
            ax1.scatter(trajectory[0, 0], trajectory[0, 1], z_vals[0], color='green', s=25, label='Start')
            ax1.scatter(trajectory[-1, 0], trajectory[-1, 1], z_vals[-1], color='red', s=25, label='End')
            ax1.legend()
        else:
            ax1.scatter(point[0], point[1], z, color='red', s=25, label='Start Point')
        title = 'Double-Well Optimization Trajectory'
        axisconfig(fig, ax1, r"$x$", r"$y$", title)
        ax1.view_init(elev=30, azim=90)

        ax2 = fig.add_subplot(1, 2, 2)
        levels = np.logspace(-1, 2.5, 20, base=10)
        cp = ax2.contour(X_dom, Y_dom, Z, levels=levels)
        cb = fig.colorbar(cp, ax=ax2)
        cb.set_label(r"$f(x, y)$", fontsize=16)
        ax2.set_title("Contour Plot Trajectory", fontsize=18)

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

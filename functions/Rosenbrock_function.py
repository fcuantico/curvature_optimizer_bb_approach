#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['text.usetex'] = True

class Rosenbrock_Function:
    """
    Rosenbrock function f(x,y) = (a - x)^2 + b * (y - x^2)^2
    Provides value, gradient, Hessian, and a curvature proxy g^T H g / ||g||^2.
    """
    def __init__(self, a=1.0, b=5.0):
        self.a = a
        self.b = b
        self.dom = (-3.0, 3.0)
        self.min = np.array([a, a**2], dtype=float)  # global minimizer

    def functionvalue(self, x, eps=1e-12):
        x0, y0 = float(x[0]), float(x[1])
        a, b = self.a, self.b

        # value
        val = (a - x0)**2 + b * (y0 - x0**2)**2

        # gradient
        gx = -2*(a - x0) - 4*b*x0*(y0 - x0**2)
        gy =  2*b*(y0 - x0**2)
        grad = np.array([gx, gy])

        # Hessian
        d2xx = 2 - 4*b*y0 + 12*b*x0**2
        d2xy = d2yx = -4*b*x0
        d2yy = 2*b
        hess = np.array([[d2xx, d2xy],
                         [d2yx, d2yy]])

        # curvature along gradient direction
        #num = grad @ (hess @ grad)
        #den = np.linalg.norm(grad)**2 + eps
        #cur = num / den
        
        return {"value": val, "grad": grad, "hess": hess}
        #return {"value": val, "grad": grad, "hess": hess, "cur": cur}

    def plotter(self, x, filename="rosenbrock_plot", show_plot=True, trajectory=None, grid_n=200):
        def axisconfig(ax, xlabel, ylabel, title):
            ax.set_xlabel(xlabel, fontsize=14)
            ax.set_ylabel(ylabel, fontsize=14)
            ax.set_title(title, fontsize=14)

        x_dom = np.linspace(*self.dom, grid_n)
        y_dom = np.linspace(*self.dom, grid_n)
        X, Y = np.meshgrid(x_dom, y_dom)

        # Evaluate true Rosenbrock surface
        Z = (self.a - X)**2 + self.b*(Y - X**2)**2

        fig = plt.figure(figsize=(14, 6))

        # 3D surface + path
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')
        surf = ax1.plot_surface(X, Y, Z, cmap=plt.cm.YlGnBu_r, alpha=0.7, linewidth=0, antialiased=True)

        if trajectory is not None:
            traj = np.asarray(trajectory, dtype=float)
            z_vals = np.array([self.functionvalue(p)["value"] for p in traj])
            ax1.plot3D(traj[:, 0], traj[:, 1], z_vals, 'k--o', linewidth=1.3, label='Trajectory')
            ax1.scatter(traj[0, 0], traj[0, 1], z_vals[0], color='green', s=30, label='Start')
            ax1.scatter(traj[-1, 0], traj[-1, 1], z_vals[-1], color='red', s=30, label='End')
            ax1.legend()
        else:
            p = np.asarray(x, dtype=float)
            ax1.scatter(p[0], p[1], self.functionvalue(p)["value"], color='red', s=30, label='Point')

        ax1.view_init(elev=30, azim=55)
        axisconfig(ax1, r"$x$", r"$y$", "Rosenbrock Optimization Trajectory")

        # Contours + path (log-spaced levels help the valley structure)
        ax2 = fig.add_subplot(1, 2, 2)
        levels = np.logspace(-1, 3, 20)
        cs = ax2.contour(X, Y, Z, levels=levels, linewidths=0.9)
        cb = fig.colorbar(cs, ax=ax2)
        cb.set_label(r"$f(x,y)$", fontsize=12)

        if trajectory is not None:
            ax2.plot(traj[:, 0], traj[:, 1], 'k--o', linewidth=1.3, label='Trajectory', zorder=3)
            ax2.scatter(traj[0, 0], traj[0, 1], color='green', s=30, label='Start', zorder=4)
            ax2.scatter(traj[-1, 0], traj[-1, 1], color='red', s=30, label='End', zorder=4)
            ax2.legend(loc='upper right')
        else:
            ax2.scatter(p[0], p[1], color='red', s=30, label='Point')

        ax2.set_aspect('equal', adjustable='box')
        ax2.set_xlim(self.dom); ax2.set_ylim(self.dom)
        ax2.set_title("Contour Plot")
        ax2.set_xlabel(r"$x$"); ax2.set_ylabel(r"$y$")

        plt.tight_layout()
        plt.savefig(filename + ".png", dpi=300, bbox_inches='tight')
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        return filename

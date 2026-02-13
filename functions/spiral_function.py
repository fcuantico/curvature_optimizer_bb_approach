
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class SpiralFunction:
    def __init__(self):
        self.dom = (-3.5, 3.5)
        self.min = np.array([0.0, 0.0])

    def functionvalue(self, x, compute_hessian=True):
        x0, y0 = x
        r = np.sqrt(x0**2 + y0**2)
        theta = np.arctan2(y0, x0)

        spiral = np.pi * r + theta / 2
        value = np.sin(spiral)**2 + r**2 / 10

        if r < 1e-12:
            grad = np.array([0.0, 0.0])
        else:
            dr_dx = x0 / r
            dr_dy = y0 / r
            dtheta_dx = -y0 / (r**2 + 1e-12)
            dtheta_dy =  x0 / (r**2 + 1e-12)

            dspiral_dr = np.pi
            dspiral_dtheta = 0.5

            dfdspiral = 2 * np.sin(spiral) * np.cos(spiral)
            df_dr = dfdspiral * dspiral_dr + r / 5
            df_dtheta = dfdspiral * dspiral_dtheta

            df_dx = df_dr * dr_dx + df_dtheta * dtheta_dx
            df_dy = df_dr * dr_dy + df_dtheta * dtheta_dy
            grad = np.array([df_dx, df_dy])

        hess = np.zeros((2, 2))
        if compute_hessian:
            eps = 1e-5
            for i in range(2):
                for j in range(2):
                    dx = np.zeros(2)
                    dx[i] += eps
                    dx[j] += eps
                    fpp = self.functionvalue(x + dx, compute_hessian=False)['value']
                    fpm = self.functionvalue(x + dx * np.array([1, -1]), compute_hessian=False)['value']
                    fmp = self.functionvalue(x + dx * np.array([-1, 1]), compute_hessian=False)['value']
                    fmm = self.functionvalue(x - dx, compute_hessian=False)['value']
                    hess[i, j] = (fpp - fpm - fmp + fmm) / (4 * eps**2)

        norm_grad = np.linalg.norm(grad)
        curvature = (grad @ hess @ grad) / (norm_grad**2 + 1e-12)

        return {
            'value': value,
            'grad': grad,
            'hess': hess,
            'cur': curvature
        }

    def plotter(self, x, filename="spiral_plot", show_plot=True, trajectory=None):
        def axisconfig(fig, ax, xlabel, ylabel, title):
            ax.set_xlabel(xlabel, fontsize=20)
            ax.set_ylabel(ylabel, fontsize=18)
            ax.set_title(title, fontsize=18)

        point = x
        z = self.functionvalue(point)['value']
        x_dom = np.linspace(-3.5, 3.5, 400)
        y_dom = np.linspace(-3.5, 3.5, 400)
        X_dom, Y_dom = np.meshgrid(x_dom, y_dom)
        Z = np.zeros_like(X_dom)

        for i in range(X_dom.shape[0]):
            for j in range(X_dom.shape[1]):
                val = self.functionvalue(np.array([X_dom[i, j], Y_dom[i, j]]), compute_hessian=False)['value']
                Z[i, j] = val

        fig = plt.figure(figsize=(14, 6))
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')

        if trajectory is not None:
            trajectory = np.array(trajectory)
            z_vals = np.array([self.functionvalue(p, compute_hessian=False)['value'] for p in trajectory])
            ax1.plot_surface(X_dom, Y_dom, Z, cmap=plt.cm.viridis, alpha=0.6)
            ax1.plot3D(trajectory[:, 0], trajectory[:, 1], z_vals, 'k--o', linewidth=1.5, label='Trajectory')
            ax1.scatter(trajectory[0, 0], trajectory[0, 1], z_vals[0], color='green', s=25, label='Start')
            ax1.scatter(trajectory[-1, 0], trajectory[-1, 1], z_vals[-1], color='red', s=25, label='End')
            ax1.legend()
        else:
            ax1.scatter(point[0], point[1], z, color='red', s=25, label='Start Point')

        ax1.view_init(elev=30, azim=90.0)
        axisconfig(fig, ax1, r"$x$", r"$y$", "Spiral Optimization Trajectory")

        ax2 = fig.add_subplot(1, 2, 2)
        cp = ax2.contour(X_dom, Y_dom, Z, levels=30, cmap='viridis')
        cb = fig.colorbar(cp, ax=ax2)
        cb.set_label(r"$f(x, y)$", fontsize=16)
        ax2.set_title(r"Contour Plot Trajectory", fontsize=18)

        if trajectory is not None:
            ax2.plot(trajectory[:, 0], trajectory[:, 1], 'k--o', linewidth=1.5, label='Trajectory', zorder=2)
            ax2.scatter(trajectory[0, 0], trajectory[0, 1], color='green', s=25, label='Start', zorder=5)
            ax2.scatter(trajectory[-1, 0], trajectory[-1, 1], color='red', s=25, label='End', zorder=5)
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

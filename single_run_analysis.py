
import numpy as np
from tabulate import tabulate
#from analysis_tools import OptimizerAnalyzer


class SingleRunAnalyzer:
    def __init__(self, method_fn, function_class, num_runs=1, bounds=((-5, 5), (-5, 5))):
        self.method_fn = method_fn
        self.function_class = function_class
        self.num_runs = num_runs
        self.bounds = bounds
        self.results = []
        self.function = function_class()
        self.dimension = 2

    def generate_random_points(self):
        return [np.random.uniform(low=[self.bounds[0][0], self.bounds[1][0]],
                                  high=[self.bounds[0][1], self.bounds[1][1]])
                for _ in range(self.num_runs)]

    def run_optimizations(self, external_points=None):
        points = external_points if external_points is not None else self.generate_random_points()
        for x0 in points:
            result = self.method_fn(self.function, function_name=self.function_class.__name__,
                                    method_name=self.method_fn.__name__, x0=x0)
            self.results.append({'x0': x0, 'result': result})

    def compute_statistics(self):
        converged = [r for r in self.results if r['result']['converged']]
        failed = len(self.results) - len(converged)
        step_counts = [r['result']['steps'] for r in converged]
        if step_counts:
            avg_steps = np.mean(step_counts)
            std_steps = np.std(step_counts)
            min_step_point = np.round(converged[np.argmin(step_counts)]['x0'], 4).tolist()
            max_step_point = np.round(converged[np.argmax(step_counts)]['x0'], 4).tolist()
        else:
            avg_steps = std_steps = 0
            min_step_point = max_step_point = None

        table = [
            ["Total Runs", self.num_runs],
            ["Converged", len(converged)],
            ["Failed", failed],
            ["Success Rate", f"{100 * len(converged) / self.num_runs:.2f}%"],
            ["Avg Steps", f"{avg_steps:.2f}"],
            ["Std Dev Steps", f"{std_steps:.2f}"],
            ["Fastest Convergence", min_step_point],
            ["Slowest Convergence", max_step_point],
        ]
        print(tabulate(table, headers=["Metric", "Value"], tablefmt="fancy_grid"))

    def plot_diagnostics_for_single(self):
        if self.num_runs != 1:
            print("Diagnostic plots only available for a single run.")
            return

        result = self.results[0]['result']
        method_name = self.method_fn.__name__
        self.function.plotter(result['x'], trajectory=result['trajectory'], show_plot=True)
    
       

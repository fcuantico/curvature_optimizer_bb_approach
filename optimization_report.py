#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 08:34:42 2025

@author: leothan
"""

import os
import subprocess
from jinja2 import Template

def generate_optimizer_report(results, plot_path, base_name="optimizer_report", 
                              output_dir="reports",func_name="Unknown Function"):
    """
    Generate a LaTeX PDF report of optimization results including a table and a plot.

    Parameters:
        results (list of dict): Each dict must contain 'method', 'steps', 'time', and 'converged'
        plot_path (str): Path to a plot file (PDF, PNG, etc.)
        base_name (str): Base name for output .tex/.pdf/.json
        output_dir (str): Directory where output files will be stored
    """
    import json
    os.makedirs(output_dir, exist_ok=True)

    tex_path = os.path.join(output_dir, f"{base_name}.tex")
    pdf_path = os.path.join(output_dir, f"{base_name}.pdf")
    summary_path = os.path.join(output_dir, f"{base_name}_summary.json")
    plot_basename = os.path.basename(plot_path)

    latex_template = r"""
    \documentclass{article}
    \usepackage{graphicx}
    \usepackage{booktabs}
    \usepackage[margin=1in]{geometry}
    \begin{document}

    \section*{Optimization Report for {{ func_name }}}

    \subsection*{Results Summary}
    \begin{tabular}{lcccc}
    \toprule
    Method & Initial Point & Steps & Time & Converged \\
    \midrule
    {% for row in data %}
    {{ row.method }} & {{row.InitialPoint}} &{{ row.steps }} & {{ row.time }} & {{ row.converged }} \\
    {% endfor %}
    \bottomrule
    \end{tabular}

    \vspace{1cm}

    \subsection*{Convergence Plot}
    \begin{center}
    \includegraphics[width=0.9\textwidth]{ {{ plot_basename }} }
    \end{center}

    \end{document}
    """

    template = Template(latex_template)
    rendered = template.render(data=results, plot_basename=plot_basename, 
                               func_name=func_name)

    with open(tex_path, "w") as f:
        f.write(rendered)

    #subprocess.run(["pdflatex", tex_path])
    subprocess.run(["pdflatex", base_name + ".tex"], cwd=output_dir)

    # Clean up auxiliary files
    for ext in ["aux", "log"]:
        try:
            os.remove(os.path.join(output_dir, f"{base_name}.{ext}"))
        except FileNotFoundError:
            pass
    # for ext in ["aux", "log"]:
    #     try:
    #         os.remove(tex_path.replace(".tex", f".{ext}"))
    #     except FileNotFoundError:
    #         pass

    # Save results summary
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"PDF generated: {pdf_path}")

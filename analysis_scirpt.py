#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 25 13:38:50 2025

@author: leothan
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 25 13:38:50 2025

@author: leothan
"""

from methods.SE_euler_mod_timestep import SE_mod_timestep
from methods.SE_mod_timestep_with_effec_numerical_curvature import SE_mod_timestep_numerical_curv
from methods.bkeuler_fire import Bk_euler_fire
from functions.paraboloid_function import Pbloid_Function
from functions.maytas_funtion import Maytas_Function
from single_run_analysis import SingleRunAnalyzer
import numpy as np

# ================================
# Shared random points for fairness
# ================================



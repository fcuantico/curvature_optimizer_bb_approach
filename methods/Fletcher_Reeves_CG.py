#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 13:48:06 2025

@author: leothan
"""
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np

def fletcher_reeves_CG(g_prev, g_curr, d_prev, eps: float = 1e-12):
    """
    Fletcher–Reeves update in *gradient* form:
        d_k = -g_k + beta * d_{k-1},  beta = (g_k·g_k)/(g_{k-1}·g_{k-1})
    """
    g_prev = np.asarray(g_prev, dtype=float)
    g_curr = np.asarray(g_curr, dtype=float)
    d_prev = np.asarray(d_prev, dtype=float)

    den  = float(np.dot(g_prev, g_prev))
    beta = 0.0 if (not np.isfinite(den) or den <= eps) else float(np.dot(g_curr, g_curr) / den)
    return -g_curr + beta * d_prev

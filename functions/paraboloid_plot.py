#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug  9 10:42:07 2023

@author: leothan
"""
"""
NOTE (IMPORTANT): This does not gives the graph in cartesian coordinates
since the angle only give values withing -pi/2 and pi/2. Thus, we need to do
the graph in polar coordinates

"""



# Imported packages:
import numpy as np
import matplotlib as mpl
from mpl_toolkits import mplot3d
import matplotlib.pyplot as plt 

# Activating latex rendering text
plt.rcParams['text.usetex'] = True

fig, axes = plt.subplots(1,1,figsize=(12,7),subplot_kw={'projection': '3d'})



def title_and_labels(ax):
    #ax.set_title('Paraboloid', fontsize = 25)
    ax.set_xlabel("$x$", fontsize=16)
    ax.set_ylabel("$y$", fontsize=16)
    #ax.set_zlabel("$f(x,y)$", fontsize=16)
    


b = 4.0
    
x =  np.linspace(-4.5, 4.5, 100)
y =  np.linspace(-4.5, 4.5, 100)

X, Y = np.meshgrid(x,y)

E = lambda x,y: b*x**2  + y**2

Z = E(X,Y)

#----- 3d-plot-------------------------------------------------------
p = axes.plot_surface(X, Y, Z, cmap=plt.cm.YlGnBu_r,alpha=0.5)
#--------------------------------------------------------------------

#---------- Contour plot --------------------------------------------
norm = mpl.colors.Normalize(-abs(Z).max(), abs(Z).max())
#levels = np.logspace(-10, 10, 20, base= 10)
cp = axes.contour(X, Y, E(X,Y), cmap=plt.cm.YlGnBu_r, zdir='z', offset=0,
                  norm=norm, levels = 30)
#----------------------------------------------------------------------


title_and_labels(axes)


axes.set_zlim(0, 50)
#fig.colorbar(p, shrink=0.5, aspect=10)

#-------------
plt.ion() # <-- To be able to close graph and keep working
#-------------  on the console without the console getting stuck



plt.savefig('paraboloid.png', bbox_inches='tight')
plt.show()


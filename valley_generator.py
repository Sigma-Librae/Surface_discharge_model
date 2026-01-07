# -*- coding: utf-8 -*-
"""
Synthetic valley topography generator (meandering river with asymmetric hillslopes)

This script builds a 2D elevation surface Z(x, y) on a regular grid:
- A meandering river centerline Xm(y) whose amplitude decreases upstream
- Different characteristic hillslope length scales on the two valley sides,
  swapping between "steep" and "shallow" along the meander phase
- A stretched-exponential cross-valley elevation shape
- Added white-noise roughness in elevation
- Pit removal to eliminate local minima (depressions)

Outputs:
- A 3D surface plot and white contour lines
- A NumPy .npz file: topodata.npz containing X, Y, Z
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# Import pit removal utilities from your main model module
from Surface_discharge_model import create_edge, delete_edge, pit_removal


# =============================================================================
# Parameters (all distances in meters)
# =============================================================================

P = 1000.0   # period of meanders [m]
a0 = 200.0   # meander amplitude at outlet [m]

lambda1 = 500.0  # characteristic length scale [m]
lambda2 = 50.0   # characteristic length scale [m]

E = 1.7      # exponent controlling cross-valley profile shape [-]
z0 = 10.0    # base level [m]

sigma_z = 0.1  # std dev of elevation noise [m]

Lx = 1200.0  # width extent [m]
Ly = 4000.0  # length extent [m]
dx = 10.0    # grid spacing [m]


# =============================================================================
# Grid generation
# =============================================================================

x = np.arange(-Lx / 2 + dx / 2, Lx / 2, dx)
y = np.arange(dx / 2, Ly, dx)
X, Y = np.meshgrid(x, y)


# =============================================================================
# River centerline (meandering in x as a function of y)
# =============================================================================

a = a0 * (1.0 - Y / Ly)
phase = (Y / P) * 2.0 * np.pi
Xm = a * np.cos(phase)


# =============================================================================
# Hillslope length scales: swapping with meander phase
# =============================================================================

wght = 0.5 * np.cos(phase) + 0.5
lambda_s = wght * lambda1 + (1.0 - wght) * lambda2
lambda_f = (1.0 - wght) * lambda1 + wght * lambda2

Lam = lambda_s.copy()
Lam[X > Xm] = lambda_f[X > Xm]


# =============================================================================
# Elevation model
# =============================================================================

dz = z0 * (1.0 - Y / Ly)
Z = z0 - dz * np.exp(- (np.abs(X - Xm) / Lam) ** E)

rng = np.random.default_rng()
Z = Z + rng.normal(loc=0.0, scale=sigma_z, size=Z.shape)


# =============================================================================
# Pit removal (imported)
# =============================================================================
# The pit remover ignores a 2-cell margin. Adding an edge provides a clean buffer
# so pits near the true domain boundary are not modified unintentionally.

Z_edge = create_edge(Z)       # add a 1-cell border
Z_edge = pit_removal(Z_edge)  # remove pits in the interior (of the edged DEM)
Z = delete_edge(Z_edge)       # return to original domain size


# =============================================================================
# Visualization
# =============================================================================

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(
    X, Y, Z,
    cmap=cm.cividis,
    linewidth=0,
    antialiased=True,
    edgecolor="none",
)

levels = np.arange(-100.0, 100.0 + z0 / 20.0, z0 / 20.0)
ax.contour3D(X, Y, Z, levels=levels, colors="w", linewidths=0.6)

ax.set_xlim(-Lx / 2, Lx / 2)
ax.set_ylim(0.0, Ly)
ax.set_zlim(0.0, 20.0)

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_zlabel("z [m]")
ax.view_init(elev=25, azim=-60)

mappable = cm.ScalarMappable(cmap=cm.cividis)
mappable.set_array(Z)
fig.colorbar(mappable, ax=ax, shrink=0.7, pad=0.08, label="Elevation z [m]")

plt.tight_layout()
plt.show()


# =============================================================================
# Save output
# =============================================================================

np.savez("topodata.npz", X=X, Y=Y, Z=Z)

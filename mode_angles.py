"""Theoretical angle of incidence of a guided mode in a slab waveguide.

Solves the phase condition of mode m in a GeO2 core with a FEP cladding, for a
wavelength of 3 um in the core, with Brent's method. The effective refractive
index of the mode is n_core * sin(angle). The script prints the angle of mode
m = 0 in a two-mode waveguide and plots the function whose root is the angle.

For other modes, change multimode, m and the bracket given to brentq.

Run: python mode_angles.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq


# Phase condition: its roots are the angles of incidence of the modes
def f(theta_i):
    return (np.sqrt((n_core / n_cladding) ** 2 * np.sin(theta_i) ** 2 - 1) / (n_cladding * np.cos(theta_i) / n_core)) \
        - np.tan((h * k_core * np.cos(theta_i) - m * np.pi) / 2)


# Material properties, wavelength in the core (in meters) and mode number
n_core = np.sqrt(2.4)
n_cladding = np.sqrt(1.8)
lambda_core = 3 * 10 ** (-6)
k_core = 2 * np.pi / lambda_core
m = 0

# (0) Monomode waveguide (1) Multimode waveguide
multimode = 1

# Core height that allows m_max modes
num_aperture = np.sqrt(n_core ** 2 - n_cladding ** 2)
if multimode == 0:
    m_max = 1
elif multimode == 1:
    m_max = 2
core_radius = (lambda_core * n_core * m_max) / (4 * num_aperture)
h = 2 * core_radius

angles = [63, 64, 65, 67, 69, 70, 72, 74, 75, 77, 78, 78.48, 79, 80, 88]
sols = []

# Find the root between 77 and 80 degrees
root = brentq(f, np.deg2rad(77), np.deg2rad(80))
print("First root: ", np.rad2deg(root))

for angle in angles:
    angle_rad = np.deg2rad(angle)
    sols.append(f(angle_rad))

plt.plot(angles, sols)
plt.show()

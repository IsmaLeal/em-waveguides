"""FDTD simulation of a pulse in a slab waveguide with a 90-degree bend.

An oscillating Gaussian pulse travels along a horizontal single-mode waveguide
(GeO2 core, FEP cladding), goes through a quarter of a circumference and leaves
along a vertical section. The flux of the Poynting vector is added up over time
across the core before and after the bend; the ratio of both is the fraction of
the energy that survives. It is computed for five radii of curvature, from
20 um to 500 um, and plotted against the radius relative to the core height.

Run: python bent_waveguide.py
The grid grows with the radius, so the last radii take much longer than the
first ones. Every radius has its own stopping time inside the main loop: to use
a new radius, add its stopping time there.
"""
import numpy as np
import matplotlib.pyplot as plt

# Material shape and properties
cladding_eps = 1.8
cladding_mu = 1

core_eps = 2.4
core_mu = 1

# (1) Metallic arms
metallic = 1

# (0) Monomode waveguide (1) Multimode waveguide
multimode = 0

# Calculate maximum refractive index
n_core = np.sqrt(core_eps * core_mu)

# Advanced mesh settings
W = 2  # how many frequency standard deviations to include
S = 13  # mesh points per wavelength
N = 1 / 3  # time stability factor

# Physical constants
c0 = 3 * (10 ** 8)
eps0 = 8.854 * 10 ** (-12)
mu0 = 1.257 * 10 ** (-6)


# Ratio of the energy after the bend to the energy before it. The radius is in meters,
# the side of the grid in wavelengths, and the position of the metallic arms in grid points
def curved_intensity(radius, length, x_metallic_points):

    # Define pulse parameters (user inputs in frequency domain, code converts to time domain)
    sigma_w = 0.1e14  # Frequency bandwidth (in radians per second)
    w0 = 4.05e14  # Central frequency of the pulse (in radians per second)
    w_max = w0 + W * sigma_w  # Maximum frequency
    sigma_t = 1 / sigma_w  # Time bandwidth
    t0 = 5 * sigma_t  # Central time
    t_max = t0 + 8 * sigma_t
    lambda_core = 2 * np.pi * c0 / (w0 * n_core)

    # Create grid
    # Spatial spacing
    lambda_min = 2 * np.pi * c0 / (w_max * n_core)  # minimum wavelength
    ds = lambda_min / S
    # Time spacing
    choices = [N * ds / c0, np.pi / w_max]
    dt = min(choices)

    # Define spatial size for the grid (in meters)
    buffer_width = 3  # Number of additional grid points for the buffer zone
    length_x = length * lambda_min + 2 * buffer_width * ds
    length_y = length * lambda_min + 2 * buffer_width * ds

    # Create array
    x, y = np.meshgrid(np.arange(0, length_x, ds), np.arange(0, length_y, ds))

    # Convert to spatial steps
    nx = len(x)
    ny = len(y)

    # Waveguide parameters
    x_value_vertical = 10 * length_x / 11
    y_value_horizontal = 10 * length_y / 11
    num_aperture = np.sqrt(core_eps * core_mu - cladding_eps * cladding_mu)
    if multimode == 0:
        m_max = 1
    elif multimode == 1:
        m_max = 2
    core_radius = (lambda_core * n_core * m_max) / (4 * num_aperture)
    h = 2 * core_radius

    outer_radius = radius
    inner_radius = outer_radius - 2 * core_radius
    centre_x = x_value_vertical - outer_radius
    centre_y = y_value_horizontal - outer_radius

    # Core horizontal
    mask_horizontal = (y >= y_value_horizontal - 2 * core_radius) & \
                      (y <= y_value_horizontal) & (x >= 0) & (x <= centre_x)

    # Core vertical
    mask_vertical = (x >= x_value_vertical - 2 * core_radius) & \
                    (x <= x_value_vertical) & (y >= 0) & (y <= centre_y)

    # Core curved
    mask_curved = ((x - centre_x) ** 2 + (y - centre_y) ** 2 >= inner_radius ** 2) & \
                  ((x - centre_x) ** 2 + (y - centre_y) ** 2 <= outer_radius ** 2) & \
                  (x >= centre_x) & (y >= centre_y)

    # Initialise arrays
    eps_waveguide = np.ones((ny, nx)) * eps0
    mu_waveguide = np.ones((ny, nx)) * mu0

    # Cladding
    eps_waveguide[:] = cladding_eps * eps0
    mu_waveguide[:] = cladding_mu * mu0

    # Core
    eps_waveguide[mask_horizontal] = core_eps * eps0
    eps_waveguide[mask_curved] = core_eps * eps0
    eps_waveguide[mask_vertical] = core_eps * eps0

    mu_waveguide[mask_horizontal] = core_mu * mu0
    mu_waveguide[mask_curved] = core_mu * mu0
    mu_waveguide[mask_vertical] = core_mu * mu0

    eps = eps_waveguide
    mu = mu_waveguide

    # Specify whether absorbing walls (True) or not (False)
    absorbing_walls_x = True
    absorbing_walls_y = True

    # Define E_x, E_y, and H_z @ tn
    Ex_n = np.zeros((ny, nx))  # used matrix notation ij so that x appears in the horizontal direction
    Ey_n = np.zeros((ny, nx))
    Hz_n = np.zeros((ny, nx))

    # Define E_x, E_y, H_z @ t(n+1)
    Ex_nplus1 = np.zeros((ny, nx))
    Ey_nplus1 = np.zeros((ny, nx))
    Hz_nplus1 = np.zeros((ny, nx))

    # Position of the excitation
    x0 = 1 + buffer_width
    y0 = round((y_value_horizontal - core_radius) / ds)

    def oscillating_pulse(t):  # Define oscillating Gaussian pulse
        return np.cos(w0 * t) * np.exp(- (t - t0) ** 2 / (2 * (sigma_t ** 2)))

    # Save the excitation for each time iteration
    excitations = []
    for i in range(round(t_max / dt)):
        excitations.append(oscillating_pulse(i * dt))

    # Create animation
    vmax = max(excitations) * np.sqrt(eps0 / mu0)
    fig1, ax1 = plt.subplots()
    mesh = ax1.pcolormesh(x, y, Hz_n, cmap="BuPu")
    cbar = fig1.colorbar(mesh)

    # Energy before and after turn
    energy_pre = 0
    energy_post = 0

    # Iterations
    i = 0
    while True:
        # Update equations
        Hz_nplus1[1:ny - 1, 1:nx - 1] = Hz_n[1:ny - 1, 1:nx - 1] + (dt / (mu[1:ny - 1, 1:nx - 1] * ds)) * \
            ((Ex_n[0:ny - 2, 1:nx - 1] - Ex_n[1:ny - 1, 1:nx - 1]) -
             (Ey_n[1:ny - 1, 2:nx] - Ey_n[1:ny - 1, 1:nx - 1]))

        Ex_nplus1[1:ny - 1, 1:nx - 1] = Ex_n[1:ny - 1, 1:nx - 1] + (dt / (eps[1:ny - 1, 1:nx - 1] * ds)) * \
            (Hz_nplus1[1:ny - 1, 1:nx - 1] - Hz_nplus1[2:ny, 1:nx - 1])

        Ey_nplus1[1:ny - 1, 1:nx - 1] = Ey_n[1:ny - 1, 1:nx - 1] - (dt / (eps[1:ny - 1, 1:nx - 1] * ds)) * \
            (Hz_nplus1[1:ny - 1, 1:nx - 1] - Hz_nplus1[1:ny - 1, 0:nx - 2])

        # Metallic arms
        x_metallic = x_metallic_points * ds
        if metallic == 1:
            mask_metallic = ((y > y_value_horizontal) | (y < y_value_horizontal - h)) & \
                            (x >= x_metallic) & (x < x_metallic + 2 * ds)
            Hz_nplus1[mask_metallic] = 0
            Ey_nplus1[mask_metallic] = 0
            Ex_nplus1[mask_metallic] = 0

        # Excitation
        if i < len(excitations):
            Hz_n[y0, x0] = np.sqrt(eps[y0, x0] / mu[y0, x0]) * excitations[i]

        # Absorbing walls conditions
        if absorbing_walls_x:
            # Left wall
            Hz_nplus1[0:ny, 0:buffer_width] = Hz_n[0:ny, 0:buffer_width] * (1 - c0 * dt / ds) + \
                Hz_n[0:ny, 1:buffer_width + 1] * (c0 * dt / ds)
            Ey_nplus1[0:ny, 0:buffer_width] = Ey_n[0:ny, 0:buffer_width] * (1 - c0 * dt / ds) + \
                Ey_n[0:ny, 1:buffer_width + 1] * (c0 * dt / ds)
            Ex_nplus1[0:ny, 0:buffer_width] = Ex_n[0:ny, 0:buffer_width] * (1 - c0 * dt / ds) + \
                Ex_n[0:ny, 1:buffer_width + 1] * (c0 * dt / ds)

            # Right wall
            Hz_nplus1[0:ny, nx - buffer_width:nx] = Hz_n[0:ny, nx - buffer_width:nx] * (1 - c0 * dt / ds) + \
                Hz_n[0:ny, nx - buffer_width - 1:nx - 1] * (c0 * dt / ds)
            Ey_nplus1[0:ny, nx - buffer_width:nx] = Ey_n[0:ny, nx - buffer_width:nx] * (1 - c0 * dt / ds) + \
                Ey_n[0:ny, nx - buffer_width - 1:nx - 1] * (c0 * dt / ds)
            Ex_nplus1[0:ny, nx - buffer_width:nx] = Ex_n[0:ny, nx - buffer_width:nx] * (1 - c0 * dt / ds) + \
                Ex_n[0:ny, nx - buffer_width - 1:nx - 1] * (c0 * dt / ds)

        if absorbing_walls_y:
            # Bottom wall
            Hz_nplus1[0:buffer_width, 0:nx] = Hz_n[0:buffer_width, 0:nx] * (1 - c0 * dt / ds) + \
                Hz_n[1:buffer_width + 1, 0:nx] * (c0 * dt / ds)
            Ey_nplus1[0:buffer_width, 0:nx] = Ey_n[0:buffer_width, 0:nx] * (1 - c0 * dt / ds) + \
                Ey_n[1:buffer_width + 1, 0:nx] * (c0 * dt / ds)
            Ex_nplus1[0:buffer_width, 0:nx] = Ex_n[0:buffer_width, 0:nx] * (1 - c0 * dt / ds) + \
                Ex_n[1:buffer_width + 1, 0:nx] * (c0 * dt / ds)

            # Top wall
            Hz_nplus1[ny - buffer_width:ny, 0:nx] = Hz_n[ny - buffer_width:ny, 0:nx] * (1 - c0 * dt / ds) + \
                Hz_n[ny - buffer_width - 1:ny - 1, 0:nx] * (c0 * dt / ds)
            Ey_nplus1[ny - buffer_width:ny, 0:nx] = Ey_n[ny - buffer_width:ny, 0:nx] * (1 - c0 * dt / ds) + \
                Ey_n[ny - buffer_width - 1:ny - 1, 0:nx] * (c0 * dt / ds)
            Ex_nplus1[ny - buffer_width:ny, 0:nx] = Ex_n[ny - buffer_width:ny, 0:nx] * (1 - c0 * dt / ds) + \
                Ex_n[ny - buffer_width - 1:ny - 1, 0:nx] * (c0 * dt / ds)

        # Animation
        if i % 200 == 0:
            mesh.set_array(Hz_n)
            cbar.set_label("Magnetic field amplitude")
            ax1.axis("equal")
            ax1.set_aspect("equal", adjustable="box")
            mesh.set_clim(vmin=-vmax / 10, vmax=vmax / 10)
            plt.pause(0.01)

            # Title: time in nanoseconds
            time_ns = round(i * dt * (10 ** 9), 4)
            ax1.set_title(f"Simulation time: {time_ns} ns")

            # x-axis
            ax1.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
            ax1.xaxis.offsetText.set_fontsize(12)
            ax1.set_xlabel("x (m)")

            # y-axis
            ax1.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
            ax1.yaxis.offsetText.set_fontsize(12)
            ax1.set_ylabel("y (m)")

            # Core walls
            ax1.axhline(y=y_value_horizontal, xmin=0, xmax=centre_x, color="black", linewidth=0.08)
            ax1.axhline(y=y_value_horizontal - h, xmin=0, xmax=centre_x, color="black", linewidth=0.08)

        # Energy before turn
        x_pre = centre_x / 2
        mask_pre = (x >= x_pre) & (x < x_pre + ds) & \
                   (y <= y_value_horizontal) & \
                   (y >= y_value_horizontal - h)
        Hz_pre = Hz_n[mask_pre]
        Ey_pre = Ey_n[mask_pre]
        energy_pre += np.sum(Hz_pre * Ey_pre * ds) * dt

        # Energy after turn
        y_post = centre_y - (4.5 * ds)
        mask_post = (y >= y_post) & (y < y_post + ds) & \
                    (x <= x_value_vertical) & \
                    (x >= x_value_vertical - h)
        Hz_post = Hz_n[mask_post]
        Ex_post = Ex_n[mask_post]
        energy_post += np.sum(Hz_post * Ex_post * ds) * dt

        # Update present time equations for the next iteration
        Ey_n = Ey_nplus1
        Ex_n = Ex_nplus1
        Hz_n = Hz_nplus1

        # Next iteration
        i += 1

        # Stop iteration depending on the radius
        if (radius == 20e-6) & (i * dt * 10 ** 9 > 0.0019):
            break

        elif (radius == 50e-6) & (i * dt * 10 ** 9 > 0.0022):
            break

        elif (radius == 100e-6) & (i * dt * 10 ** 9 > 0.0024):
            break

        elif (radius == 200e-6) & (i * dt * 10 ** 9 > 0.0032):
            break

        elif (radius == 500e-6) & (i * dt * 10 ** 9 > 0.0060):
            break

    return energy_post / energy_pre


# Transmitted energy for each radius of curvature
energies = []
radii = []

radii1 = [20e-6, 50e-6]
lengths1 = 50
metallic1 = 300
for every_radius in radii1:
    radii.append(every_radius)
    energies.append(curved_intensity(every_radius, lengths1, metallic1))

radii2 = 100e-6
lengths2 = 80
metallic2 = 511
radii.append(radii2)
energies.append(curved_intensity(radii2, lengths2, metallic2))

radii3 = 200e-6
lengths3 = 120
metallic3 = 539
radii.append(radii3)
energies.append(curved_intensity(radii3, lengths3, metallic3))

radii4 = 500e-6
lengths4 = 250
metallic4 = 647
radii.append(radii4)
energies.append(curved_intensity(radii4, lengths4, metallic4))

# Core height (in meters)
h = 3e-6

# Relative radius
new_radii = []
for r in radii:
    new_radii.append(r / h)

abs_energies = []
for e in energies:
    abs_energies.append(abs(e))

fig4, ax4 = plt.subplots()
ax4.plot(new_radii, abs_energies)
ax4.scatter(new_radii, abs_energies, color="blue")

ax4.set_title("Relative intensity vs relative radius of curvature")
ax4.set_xlabel(r"Relative radius of curvature $\dfrac{r}{h}$")
ax4.set_ylabel("Relative intensity after the curve")

ax4.xaxis.offsetText.set_fontsize(12)
ax4.yaxis.offsetText.set_fontsize(12)

print("new radii: ", new_radii)
print("actual radii: ", radii)
print("Relative intensity: ", energies)

plt.show()

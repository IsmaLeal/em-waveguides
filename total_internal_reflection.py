"""FDTD simulation of a plane wave hitting an interface: total internal reflection.

A vertical plane wave pulse (Gaussian derivative in time) travels along x in
GeO2 and meets a tilted interface with FEP. The flux of the Poynting vector is
added up over time before and after the interface to get the fraction of energy
that is transmitted, for several angles of incidence around the critical angle
(60 degrees). The result is plotted in red against the theoretical
transmittance, in blue.

Run: python total_internal_reflection.py
It runs one simulation per angle, and for each angle it prints the simulated and
the theoretical ratio.

Limitation: the incident energy is measured only up to the height that the
interface reaches. At 80 degrees only the bottom edge of the plane wave is below
that height, and at 85 degrees none of it is, so the ratio is not meaningful at
those two angles (at 85 degrees it exceeds 1).
"""
import numpy as np
import matplotlib.pyplot as plt

# Germanium dioxide GeO2
eps_from = 2.4
mu_from = 1
n_i = np.sqrt(eps_from * mu_from)

# FEP
eps_to = 1.8
mu_to = 1
n_t = np.sqrt(eps_to * mu_to)


# Ratio of transmitted to incident energy for an angle of incidence in degrees
def plane_wave_tir(angle):
    angle_radians = np.deg2rad(angle)
    gradient_boundary = 1 / np.tan(angle_radians)

    # Calculate maximum refractive index
    n_max = np.sqrt(mu_from * eps_from)

    # Advanced mesh settings
    W = 2  # how many frequency standard deviations to include
    S = 10  # mesh points per wavelength
    N = 1 / 3  # time stability factor

    # Physical constants
    c0 = 3 * (10 ** 8)
    eps0 = 8.854 * 10 ** (-12)
    mu0 = 1.257 * 10 ** (-6)

    # Define pulse parameters (user inputs in frequency domain, code converts to time domain)
    sigma_w = 0.3 * (10 ** 15)  # Frequency bandwidth (in radians per second)
    w0 = 3 * (10 ** 15)  # Central frequency of the pulse (in radians per second)
    w_max = w0 + W * sigma_w  # Maximum frequency
    sigma_t = 1 / sigma_w  # Time bandwidth
    t0 = 5 * sigma_t  # Central time
    t_max = t0 + 10 * sigma_t

    # Create grid
    # Spatial spacing
    lambda_min = 2 * np.pi * c0 / (w_max * n_max)  # minimum wavelength
    ds = lambda_min / S
    # Time spacing
    choices = [N * ds / c0, np.pi / w_max]
    dt = min(choices)

    # Define spatial size for the grid (in meters)
    buffer_width = 3  # Number of additional grid points for the buffer zone
    length_x = 80 * lambda_min + 2 * buffer_width * ds
    length_y = 80 * lambda_min + 2 * buffer_width * ds

    # Convert to spatial steps
    nx = round(length_x / ds)
    ny = round(length_y / ds)

    # Specify whether absorbing walls (True) or not (False)
    absorbing_walls_x = True
    absorbing_walls_y = True

    # Create array
    x, y = np.meshgrid(np.arange(0, length_x, ds), np.arange(0, length_y, ds))

    # Vertical limits of the plane wave (in grid points) and tilted interface
    top_interface = round(gradient_boundary * nx) + 200
    low_interface = round((1 / 16) * (ny - buffer_width))
    planeplane = top_interface - low_interface
    mask = y > gradient_boundary * x

    eps_tilted = np.ones((ny, nx)) * eps0
    eps_tilted[mask] = eps_from * eps0
    eps_tilted[~mask] = eps_to * eps0

    mu_tilted = np.ones((ny, nx)) * mu0
    mu_tilted[mask] = mu_from * mu0
    mu_tilted[~mask] = mu_to * mu0

    eps = eps_tilted
    mu = mu_tilted

    # Define E_x, E_y, and H_z @ tn
    Ex_n = np.zeros((ny, nx))  # used matrix notation ij so that x appears in the horizontal direction
    Ey_n = np.zeros((ny, nx))
    Hz_n = np.zeros((ny, nx))

    # Define E_x, E_y, H_z @ t(n+1)
    Ex_nplus1 = np.zeros((ny, nx))
    Ey_nplus1 = np.zeros((ny, nx))
    Hz_nplus1 = np.zeros((ny, nx))

    # Plane wave x position
    PW = 1 + buffer_width

    def derivative(t):  # Define Gaussian derivative pulse
        return -(t - t0) * (1 / np.sqrt(2 * np.pi * (sigma_t ** 2))) * np.exp(-(t - t0) ** 2 / (2 * sigma_t ** 2))

    # Save the excitation for each time iteration
    excitations = []
    for i in range(round(t_max / dt)):
        excitations.append(derivative(i * dt))

    # Create animation
    vmax = max(excitations) * np.sqrt(eps0 / mu0)
    fig1, ax1 = plt.subplots()
    mesh = ax1.pcolormesh(x, y, Hz_n, cmap="BuPu")
    ax1.axis("equal")
    ax1.set_aspect("equal", adjustable="box")
    cbar = fig1.colorbar(mesh)

    # Energy after boundary
    energy_lost = 0

    # Energy before boundary
    energy_pre = 0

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

        # Excitation
        if i < len(excitations):
            # Plane wave, limited to the height of the grid
            if top_interface > ny:
                top_interface = ny
                planeplane = top_interface - low_interface
                Ey_n_inc = excitations[i] * np.ones((planeplane, 1))
                Hz_n_inc = np.sqrt(eps_from / mu_from) * excitations[i] * np.ones((planeplane, 1))

                Hz_nplus1[low_interface:top_interface, PW] = Hz_n[low_interface:top_interface, PW] + \
                    (dt / (mu[low_interface - 1:top_interface - 1, PW] * ds)) * \
                    ((Ex_n[low_interface - 1:top_interface - 1, PW] - Ex_n[low_interface:top_interface, PW]) -
                     (Ey_n[low_interface:top_interface, PW + 1] -
                      (Ey_n[low_interface:top_interface, PW] + Ey_n_inc[:, 0])))
                Ey_nplus1[low_interface:top_interface, PW] = Ey_n[low_interface:top_interface, PW] - \
                    (dt / (eps[low_interface - 1:top_interface - 1, PW] * ds)) * \
                    ((Hz_nplus1[low_interface:top_interface, PW] - Hz_n_inc[:, 0]) -
                     Hz_nplus1[low_interface:top_interface, PW - 1])
            else:
                Ey_n_inc = excitations[i] * np.ones((planeplane, 1))
                Hz_n_inc = np.sqrt(eps_from / mu_from) * excitations[i] * np.ones((planeplane, 1))

                Hz_nplus1[low_interface:top_interface, PW] = Hz_n[low_interface:top_interface, PW] + \
                    (dt / (mu[low_interface - 1:top_interface - 1, PW] * ds)) * \
                    ((Ex_n[low_interface - 1:top_interface - 1, PW] - Ex_n[low_interface:top_interface, PW]) -
                     (Ey_n[low_interface:top_interface, PW + 1] -
                      (Ey_n[low_interface:top_interface, PW] + Ey_n_inc[:, 0])))
                Ey_nplus1[low_interface:top_interface, PW] = Ey_n[low_interface:top_interface, PW] - \
                    (dt / (eps[low_interface - 1:top_interface - 1, PW] * ds)) * \
                    ((Hz_nplus1[low_interface:top_interface, PW] - Hz_n_inc[:, 0]) -
                     Hz_nplus1[low_interface:top_interface, PW - 1])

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
        if i % 300 == 0:
            mesh.set_array(Hz_n)
            cbar.set_label("Magnetic field values")
            mesh.set_clim(vmin=-vmax * 100, vmax=vmax * 100)
            plt.pause(0.01)

            # Time in nanoseconds
            time_ns = round(i * dt * (10 ** 9), 6)
            ax1.set_title(f"{time_ns} ns")
            ax1.set_xlabel("x")
            ax1.set_ylabel("y")

        # Update present time equations for the next iteration
        Ey_n = Ey_nplus1
        Ex_n = Ex_nplus1
        Hz_n = Hz_nplus1

        # Energy before boundary
        mask_pre = (x == (PW + 1) * ds) & (0 < y) & (y < gradient_boundary * (PW + 510) * ds)
        Hz_pre = Hz_n[mask_pre]
        Ey_pre = Ey_n[mask_pre]
        if i * dt <= 3.5 * 10 ** (-14):
            energy_pre += np.sum(Hz_pre * Ey_pre * ds)

        # Energy after boundary
        mask_lost = (x == (PW + 510) * ds) & (0 < y) & (y < gradient_boundary * (PW + 510) * ds)
        Hz_lost = Hz_n[mask_lost]
        Ey_lost = Ey_n[mask_lost]

        # Stop iteration depending on the angle
        if angle == 1 or angle == 10 or angle == 20:
            if i * dt <= 0.000145 * 10 ** (-9):
                energy_lost += np.ma.sum(Hz_lost * Ey_lost * ds)

            if i * dt > 0.000145 * 10 ** (-9):
                break

        else:
            if i * dt <= 0.00015 * 10 ** (-9):
                energy_lost += np.ma.sum(Hz_lost * Ey_lost * ds)

            if i * dt > 0.00015 * 10 ** (-9):
                break

        # Next iteration
        i += 1
    return energy_lost / energy_pre


# Theoretical transmittance for an angle of incidence in degrees
def transmittance(theta):
    theta_radians = np.deg2rad(theta)
    if theta <= 60:
        num = 4 * n_i * n_t * np.cos(theta_radians) * np.sqrt(1 - (n_i * np.sin(theta_radians) / n_t) ** 2)
        den = (n_t * np.cos(theta_radians) + n_i * np.sqrt(1 - (n_i * np.sin(theta_radians) / n_t) ** 2)) ** 2
    if theta >= 60:
        num = 0
        den = 1
    return num / den


angles = [1, 10, 20, 30, 40, 50, 55, 58, 60, 63, 70, 80, 85]
energies_ratio = []
theoretical_ratio = []
for angle in angles:
    result = plane_wave_tir(angle)
    energies_ratio.append(result)
    theoretical_result = transmittance(angle)
    theoretical_ratio.append(theoretical_result)
    print(result, theoretical_result)

# Plot simulated (red) and theoretical (blue) ratios
fig3, ax3 = plt.subplots()
ax3.plot(angles, energies_ratio, "-", c="red")
ax3.scatter(angles, energies_ratio, c="red", edgecolors="none")
ax3.plot(angles, theoretical_ratio, "-", c="blue")
ax3.scatter(angles, theoretical_ratio, c="blue", edgecolors="none")
ax3.set_title("Relative transmitted energy vs angle of incidence")
ax3.set_xlabel("Angle of incidence (degrees)")
ax3.set_ylabel("Ratio of transmitted vs incident energy")
plt.show()

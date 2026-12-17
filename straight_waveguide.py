"""FDTD simulation of a pulse in a straight slab waveguide, with mode analysis.

An oscillating Gaussian pulse is excited inside a GeO2 core surrounded by FEP
cladding and propagates along x. The magnetic field along the axis of the core
is then Fourier transformed in space, which gives the effective refractive
index of each guided mode. Set multimode to choose between one and two modes.

Run: python straight_waveguide.py
The field is shown live; at the end, the field along the axis and its spectrum
are plotted and the positions of the peaks are printed.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.signal import find_peaks

# Material shape and properties
cladding_eps = 1.8
cladding_mu = 1

core_eps = 2.4
core_mu = 1

# (1) Perfect metallic cladding (2) Metallic arms
metallic = 2

# (0) Monomode waveguide (1) Multimode waveguide
multimode = 1

# Calculate maximum refractive index
n_core = np.sqrt(core_eps * core_mu)

# Advanced mesh settings
W = 2  # how many frequency standard deviations to include
S = 30  # mesh points per wavelength
N = 1 / 3  # time stability factor

# Physical constants
c0 = 3 * (10 ** 8)
eps0 = 8.854 * 10 ** (-12)
mu0 = 1.257 * 10 ** (-6)

# Define pulse parameters (user inputs in frequency domain, code converts to time domain)
sigma_w = 0.1e14  # Frequency bandwidth (in radians per second)
w0 = 4.05e14  # Central frequency of the pulse (in radians per second)
w_max = w0 + W * sigma_w  # Maximum frequency
sigma_t = 1 / sigma_w  # Time bandwidth
t0 = 5 * sigma_t  # Central time
t_max = t0 + 8 * sigma_t
lambda_core = 2 * np.pi * c0 / (w0 * n_core)
k0 = w0 / c0

# Create grid
# Spatial spacing
lambda_min = 2 * np.pi * c0 / (w_max * n_core)  # minimum wavelength
ds = lambda_min / S
# Time spacing
choices = [N * ds / c0, np.pi / w_max]
dt = min(choices)

# Define spatial size for the grid (in meters)
buffer_width = 3  # Number of additional grid points for the buffer zone
length_x = 50 * lambda_min + 2 * buffer_width * ds
length_y = 5 * lambda_min + 2 * buffer_width * ds

# Create array
x, y = np.meshgrid(np.arange(0, length_x, ds), np.arange(0, length_y, ds))

# Convert to spatial steps
nx = x.shape[1]
ny = y.shape[0]

# Waveguide parameters
y_height = length_y / 2
num_aperture = np.sqrt(core_eps * core_mu - cladding_eps * cladding_mu)
cladding_radius = 2
if multimode == 0:
    m_max = 1
elif multimode == 1:
    m_max = 2
core_radius = (lambda_core * n_core * m_max) / (4 * num_aperture)
cladding_radius = cladding_radius * core_radius

# Masks
mask_core = (y >= y_height - core_radius) & (y <= y_height + core_radius)
mask_cladding = (y >= 0) & (x >= 0)

# Initialise arrays
eps_waveguide = np.ones((ny, nx)) * eps0
mu_waveguide = np.ones((ny, nx)) * mu0

# Cladding
eps_waveguide[mask_cladding] = cladding_eps * eps0
mu_waveguide[mask_cladding] = cladding_mu * mu0

# Core
eps_waveguide[mask_core] = core_eps * eps0
mu_waveguide[mask_core] = cladding_mu * mu0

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
x0 = 10 + buffer_width
y0 = round(ny / 2)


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
ax1.axis("equal")
ax1.set_aspect("equal", adjustable="box")
cbar = fig1.colorbar(mesh)

# Field along the axis of the core, for the Fourier transform
H_Fourier = []
x_Fourier = []
for x_value in range(nx):
    x_Fourier.append(x_value * ds)

# Iterations
i = 0
while True:
    # Update equations
    Hz_nplus1[1:ny - 1, 1:nx - 1] = Hz_n[1:ny - 1, 1:nx - 1] + (dt / (mu[1:ny - 1, 1:nx - 1] * ds)) * \
        ((Ex_n[0:ny - 2, 1:nx - 1] - Ex_n[1:ny - 1, 1:nx - 1]) - (Ey_n[1:ny - 1, 2:nx] - Ey_n[1:ny - 1, 1:nx - 1]))

    Ex_nplus1[1:ny - 1, 1:nx - 1] = Ex_n[1:ny - 1, 1:nx - 1] + (dt / (eps[1:ny - 1, 1:nx - 1] * ds)) * \
        (Hz_nplus1[1:ny - 1, 1:nx - 1] - Hz_nplus1[2:ny, 1:nx - 1])

    Ey_nplus1[1:ny - 1, 1:nx - 1] = Ey_n[1:ny - 1, 1:nx - 1] - (dt / (eps[1:ny - 1, 1:nx - 1] * ds)) * \
        (Hz_nplus1[1:ny - 1, 1:nx - 1] - Hz_nplus1[1:ny - 1, 0:nx - 2])

    # Metallic walls
    x_metallic = round(nx / 7) * ds
    if metallic == 1:
        # Grid rows nearest to the two walls of the core
        mask_metallic = (np.abs(y - (y_height - core_radius)) <= ds / 2) | \
                        (np.abs(y - (y_height + core_radius)) <= ds / 2)

    elif metallic == 2:
        mask_metallic = (y >= y_height + cladding_radius) & (x == x_metallic) | \
                        (y <= y_height - cladding_radius) & (x == x_metallic)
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
    if i % 400 == 0:
        mesh.set_array(Hz_n)
        cbar.set_label("Magnetic field amplitude")
        mesh.set_clim(vmin=-vmax / 10, vmax=vmax / 10)
        plt.pause(0.001)

        # x-label
        ax1.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax1.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
        ax1.xaxis.offsetText.set_fontsize(12)
        ax1.set_xlabel("x (m)")

        # y-label
        ax1.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax1.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
        ax1.yaxis.offsetText.set_fontsize(12)
        ax1.set_ylabel("y (m)")

        # Metallic arms
        ax1.axvline(x=x_metallic, ymin=(y_height + core_radius + ds) / length_y, ymax=1, color="red", linewidth=0.2)
        ax1.axvline(x=x_metallic, ymin=0, ymax=(y_height - core_radius - ds) / length_y, color="red", linewidth=0.2)

        # Core walls
        ax1.axhline(y=y_height + core_radius, xmin=0, xmax=nx, color="black", linewidth=0.08)
        ax1.axhline(y=y_height - core_radius, xmin=0, xmax=nx, color="black", linewidth=0.08)

    # Update present time equations for the next iteration
    Ey_n = Ey_nplus1
    Ex_n = Ex_nplus1
    Hz_n = Hz_nplus1

    # Next iteration
    i += 1

    # Save the field along the axis when the time rounds to 0.0009 ns, then stop
    if round(i * dt * 10 ** 9, 4) == 0.0009:
        if len(H_Fourier) != 0:
            break
        else:
            for x_value in range(nx):
                H_Fourier.append(Hz_n[round(ny / 2), x_value])

    if round(i * dt * 10 ** 9, 4) >= 0.0010:
        break

# Plot the field along the axis
fig3, ax3 = plt.subplots()
ax3.set_xlabel("x (m)")
ax3.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
ax3.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
ax3.yaxis.offsetText.set_fontsize(12)
ax3.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
ax3.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
ax3.xaxis.offsetText.set_fontsize(12)
ax3.set_ylabel(r"H-field amplitude (A/m)")
ax3.plot(x_Fourier, H_Fourier)

# Signal's length in space domain
length = len(H_Fourier)
# Complex-valued FFT
fft_signal = np.fft.fft(H_Fourier)
# fftfreq gives cycles per sample unless the argument d=ds is specified
ks = 2 * np.pi * np.fft.fftfreq(length, d=ds) / k0
# Magnitude spectrum
spectrum = np.abs(fft_signal)

# Plot the spectrum
fig4, ax4 = plt.subplots()
ax4.set_xlabel(r"$\frac{k_{x}}{k_0} = n_{eff}$")
ax4.set_ylabel("Amplitude of the Fourier coefficients")

# Expected values for the two-mode waveguide
ax4.axvline(x=1.52, color="red")
ax4.axvline(x=1.43, color="red")
ax4.text(x=0.55, y=0.95, s="Theoretical values", transform=ax4.transAxes)

ax4.set_xlim(-3, 3)
ax4 = plt.plot(ks, spectrum)
plt.show()

# Positions of the peaks of the spectrum
threshold = 0.005
peaks_indices, _ = find_peaks(spectrum, height=threshold)
max_k = ks[peaks_indices]
print(r"Maxima at $n_{eff} = $", max_k)
print(r"and $k_x = $", max_k * k0)

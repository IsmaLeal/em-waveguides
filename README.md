# Energy loss in EM waveguides

Python code of my final-year undergraduate project in physics (King's College London, 2023). It simulates
light pulses in a two-dimensional optical fibre (a slab waveguide) and measures how much energy a pulse
loses when the waveguide bends.

Report: https://ismaleal.github.io/resources/pdf/em_waveguides.pdf

## Method

Maxwell's equations are solved with the Finite-Difference Time-Domain (FDTD) method: the fields Ex, Ey and
Hz live on a staggered grid (Yee cells) and are updated in turns, step by step in time. The edges of the
grid absorb the outgoing waves approximately. The energy that crosses a section is the flux of the Poynting
vector added up over time.

## Files

- `total_internal_reflection.py`: a plane wave hits a tilted interface between two materials. The
  transmitted energy for each angle of incidence is plotted next to the theoretical value.
- `straight_waveguide.py`: a pulse in a straight waveguide with one or two modes. The Fourier transform of
  the field along the axis gives the effective refractive index of each mode.
- `mode_angles.py`: theoretical angle of incidence of a guided mode, found numerically with Brent's method.
- `bent_waveguide.py`: a pulse goes through a 90-degree bend. The energy after the bend is divided by the
  energy before it, for radii of curvature between 20 and 500 micrometres.

## How to run

```
pip install -r requirements.txt
python straight_waveguide.py
```

Each script runs on its own and has its parameters near the top. The simulations show the magnetic field while
they run and plot the results at the end. `bent_waveguide.py` is the slow one: its grid grows with the radius
and reaches about ten million points for the last one.

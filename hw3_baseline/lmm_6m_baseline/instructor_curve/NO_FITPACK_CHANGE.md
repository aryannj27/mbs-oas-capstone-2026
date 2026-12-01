# No-FITPACK change

`sofr_curve/merton_inference.py` no longer imports `scipy.interpolate.BSpline`.
The coarse non-uniform cubic B-spline used by the Merton/Fisher diagnostic is
now evaluated directly with NumPy using the Cox--de Boor recursion and the
standard analytic first- and second-derivative identities.

This preserves the Merton diagnostic (including B, B', and B'') while avoiding
SciPy FITPACK entirely. `scipy.optimize.least_squares` remains in use for the
nonlinear calibration; it does not require FITPACK.

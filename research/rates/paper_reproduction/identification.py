"""Historical PCA, calibration identifiability, and Gauss–Newton covariance."""

from itertools import combinations

import numpy as np

from experiments.rates_engine_calibration import PARAMETERS, write_csv
from rates_research import correlation_constraints, historical_pca

from .calibration import DIRECTORY as CALIBRATION

FULL_FITS = "correlation_constraints"
MODELS = ("LMM", "SMM")


def save_historical_pca(output, figures):
    panels, history = historical_pca.run(figures)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sample.csv", [dict(curves=len(history), first=min(history), last=max(history))])
    variance, loadings = [], []
    for name, (_, (starts, vectors, shares)) in zip(MODELS, panels, strict=True):
        variance.extend(dict(model=name, pc=i, variance_pct=100 * share)
                        for i, share in enumerate(shares, start=1))
        loadings.extend(dict(model=name, reset_years=start, pc1=row[0], pc2=row[1], pc3=row[2])
                        for start, row in zip(starts, vectors, strict=True))
    write_csv(output / "variance_explained.csv", variance)
    write_csv(output / "loadings.csv", loadings)


def save_parameter_covariance(fits, output):
    """Propagate independent 1 bp quote noise using each full fit's Monte Carlo Jacobian."""
    output.mkdir(parents=True, exist_ok=True)
    variances, correlations, components = [], [], []
    for name in MODELS:
        jacobian = np.load(fits / f"{name.lower()}_full_jacobian.npy")
        _, singular_values, directions = np.linalg.svd(jacobian, full_matrices=False)
        eigenvalues = singular_values**-2
        covariance = (directions.T * eigenvalues) @ directions
        variance = np.diag(covariance)
        sd = np.sqrt(variance)
        correlation = covariance / np.outer(sd, sd)
        for label, matrix in (("covariance", covariance), ("correlation", correlation)):
            write_csv(output / f"{name.lower()}_{label}.csv", [
                dict(parameter=p, **dict(zip(PARAMETERS, row, strict=True)))
                for p, row in zip(PARAMETERS, matrix, strict=True)
            ])
        for i in np.argsort(-variance, kind="stable"):
            variances.append(dict(model=name, parameter=PARAMETERS[i], variance=variance[i],
                                  std_dev=sd[i], share_pct=100 * variance[i] / variance.sum()))
        pairs = sorted(combinations(range(len(PARAMETERS)), 2), key=lambda pair: -abs(correlation[pair]))
        correlations.extend(dict(model=name, parameter_1=PARAMETERS[i], parameter_2=PARAMETERS[j],
                                 correlation=correlation[i, j]) for i, j in pairs)
        shares = 100 * eigenvalues[::-1] / eigenvalues.sum()
        for pc, (value, vector, share, cumulative) in enumerate(
            zip(eigenvalues[::-1], directions[::-1], shares, shares.cumsum(), strict=True), start=1
        ):
            vector = vector * np.copysign(1.0, vector[np.argmax(abs(vector))])
            components.append(dict(model=name, pc=pc, jacobian_singular_rank=len(PARAMETERS) + 1 - pc,
                                   eigenvalue=value, variance_explained_pct=share, cumulative_pct=cumulative,
                                   **dict(zip(PARAMETERS, vector, strict=True))))
    write_csv(output / "parameter_variances.csv", variances)
    write_csv(output / "parameter_correlations.csv", correlations)
    write_csv(output / "principal_components.csv", components)


def run(output):
    figures = output / "figures"
    save_historical_pca(output / "historical_pca", figures)
    fits = output / FULL_FITS
    correlation_constraints.run(source=output / CALIBRATION, output=fits, figures=figures,
                                spectrum_output=output / "hybrid_jacobian_analysis", include_alternatives=False)
    save_parameter_covariance(fits, output / "gauss_newton_parameter_covariance")

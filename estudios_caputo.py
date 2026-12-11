#!/usr/bin/env python3
"""Original numerical experiments for the final Book 52 chapter.

B-Spline Collocation for Caputo Relaxation and Topological Diagnostics of
Annular Fields. The supplied solver is adapted for explicit output paths and
archival of the synthetic observations without altering the published methods.
Run CODE-LIBRO-52-ART-02-08.py to execute the chapter and its independent checks.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import BSpline
from scipy.linalg import LinAlgWarning
from scipy.optimize import linear_sum_assignment
from scipy.special import gamma, roots_jacobi
from skimage.measure import euler_number, label
from skimage.metrics import structural_similarity

warnings.filterwarnings("ignore", category=LinAlgWarning)


# -----------------------------------------------------------------------------
# Global configuration
# -----------------------------------------------------------------------------

RANDOM_SEED = 20260721
RNG = np.random.default_rng(RANDOM_SEED)
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "resultados_estudios"
SECTION_DIRS = {name: RESULTS / name for name in ("5.1", "5.2", "5.3")}


def configure_output(output_directory: Path) -> None:
    """Choose where to write the three original studies."""
    global RESULTS, SECTION_DIRS
    RESULTS = output_directory.resolve()
    SECTION_DIRS = {name: RESULTS / name for name in ("5.1", "5.2", "5.3")}
    for directory in SECTION_DIRS.values():
        directory.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


@dataclass(frozen=True)
class ExperimentConfig:
    random_seed: int = RANDOM_SEED
    relaxation_alpha: float = 0.60
    relaxation_lambda: float = 1.00
    relaxation_final_time: float = 1.00
    relaxation_bases: tuple[int, ...] = (12, 20, 32, 48)
    annulus_alpha: float = 0.72
    annulus_decay: float = 1.30
    annulus_time: float = 0.55
    annulus_inner_radius: float = 0.34
    annulus_outer_radius: float = 0.98
    annulus_cycle_radius: float = 0.72
    annulus_bases: tuple[int, ...] = (6, 8, 10, 12)
    reconstruction_alpha: float = 0.72
    reconstruction_decay: float = 1.10
    reconstruction_time: float = 0.40
    reconstruction_grid: int = 40
    reconstruction_basis: int = 14
    reconstruction_observation_fraction: float = 0.40
    reconstruction_noise_fraction: float = 0.12


CONFIG = ExperimentConfig()


# -----------------------------------------------------------------------------
# Shared mathematical utilities
# -----------------------------------------------------------------------------


def mittag_leffler(alpha: float, z: np.ndarray | float, terms: int = 180) -> np.ndarray:
    """Evaluate E_alpha(z) by a stable power series on the experiment range.

    The experiments use negative real arguments of moderate magnitude, for
    which the defining series converges rapidly. Accumulation is vectorized and
    stops early when the largest term is below machine-level tolerance.
    """

    z_array = np.asarray(z, dtype=float)
    result = np.ones_like(z_array)
    power = np.ones_like(z_array)
    for k in range(1, terms):
        power = power * z_array
        term = power / gamma(alpha * k + 1.0)
        result = result + term
        if np.max(np.abs(term)) < 2.0e-15:
            break
    return result


def clamped_breaks(number_of_basis: int, degree: int, exponent: float = 1.0,
                    interval: tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """Construct a clamped knot vector from uniformly or power-graded breaks."""

    if number_of_basis <= degree:
        raise ValueError("The number of basis functions must exceed the degree.")
    a, b = interval
    elements = number_of_basis - degree
    scaled = np.linspace(0.0, 1.0, elements + 1) ** exponent
    breaks = a + (b - a) * scaled
    return np.concatenate(
        [np.repeat(a, degree + 1), breaks[1:-1], np.repeat(b, degree + 1)]
    )


def greville_abscissae(knots: np.ndarray, degree: int) -> np.ndarray:
    """Return Greville abscissae for a clamped B-spline basis."""

    n_basis = len(knots) - degree - 1
    if degree == 0:
        return 0.5 * (knots[:n_basis] + knots[1:n_basis + 1])
    return np.array(
        [np.mean(knots[i + 1:i + degree + 1]) for i in range(n_basis)],
        dtype=float,
    )


def spline_design(x: np.ndarray, knots: np.ndarray, degree: int,
                  derivative: int = 0) -> np.ndarray:
    """Evaluate every B-spline basis function, or its derivative, at x."""

    x = np.asarray(x, dtype=float)
    n_basis = len(knots) - degree - 1
    design = np.empty((x.size, n_basis), dtype=float)
    for j in range(n_basis):
        coefficients = np.zeros(n_basis)
        coefficients[j] = 1.0
        basis = BSpline(knots, coefficients, degree, extrapolate=False)
        if derivative:
            basis = basis.derivative(derivative)
        values = basis(x)
        design[:, j] = np.nan_to_num(values, nan=0.0)
    return design


def caputo_basis_design(points: np.ndarray, knots: np.ndarray, degree: int,
                        alpha: float, quadrature_order: int = 44) -> np.ndarray:
    """Build the Caputo derivative design matrix for all B-spline functions.

    For 0 < alpha < 1,
        D_C^alpha B_j(t) = Gamma(1-alpha)^(-1)
            integral_0^t (t-s)^(-alpha) B_j'(s) ds.
    The weak endpoint singularity is integrated by Gauss-Jacobi quadrature.
    """

    points = np.asarray(points, dtype=float)
    nodes, weights = roots_jacobi(quadrature_order, -alpha, 0.0)
    matrix = np.zeros((points.size, len(knots) - degree - 1), dtype=float)
    normalizer = gamma(1.0 - alpha)
    for row, t_value in enumerate(points):
        if t_value <= 1.0e-15:
            continue
        mapped = 0.5 * t_value * (nodes + 1.0)
        derivative_values = spline_design(mapped, knots, degree, derivative=1)
        factor = (0.5 * t_value) ** (1.0 - alpha) / normalizer
        matrix[row, :] = factor * (weights @ derivative_values)
    return matrix


def normalized_l2(error: np.ndarray, reference: np.ndarray, coordinate: np.ndarray) -> float:
    """Compute a relative L2 norm using composite trapezoidal integration."""

    numerator = np.trapezoid(np.square(error), coordinate)
    denominator = np.trapezoid(np.square(reference), coordinate)
    return float(np.sqrt(numerator / max(denominator, np.finfo(float).eps)))


def observed_rates(errors: Sequence[float], element_counts: Sequence[int]) -> list[float]:
    """Compute observed algebraic convergence rates from consecutive meshes."""

    rates = [float("nan")]
    for previous_error, current_error, previous_n, current_n in zip(
        errors[:-1], errors[1:], element_counts[:-1], element_counts[1:]
    ):
        rates.append(
            float(np.log(previous_error / current_error) / np.log(current_n / previous_n))
        )
    return rates


def save_figure(fig: plt.Figure, section: str, stem: str) -> None:
    """Save a publication figure in lossless PNG and archival TIFF formats."""

    directory = SECTION_DIRS[section]
    fig.savefig(directory / f"{stem}.png")
    fig.savefig(directory / f"{stem}.tif", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def tensor_basis(x: np.ndarray, y: np.ndarray, number_of_basis: int, degree: int = 3,
                 derivative_x: int = 0, derivative_y: int = 0) -> np.ndarray:
    """Evaluate a tensor-product B-spline basis over [-1,1]^2."""

    knots = clamped_breaks(number_of_basis, degree, interval=(-1.0, 1.0))
    bx = spline_design(x, knots, degree, derivative=derivative_x)
    by = spline_design(y, knots, degree, derivative=derivative_y)
    return np.einsum("pi,pj->pij", bx, by, optimize=True).reshape(x.size, -1)


def annulus_points(number: int, inner: float, outer: float, rng: np.random.Generator,
                   missing_sector: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Sample points uniformly in area on an annulus, optionally deleting a sector."""

    accepted_x: list[np.ndarray] = []
    accepted_y: list[np.ndarray] = []
    remaining = number
    while remaining > 0:
        candidate = max(2 * remaining, 128)
        radius = np.sqrt(rng.uniform(inner ** 2, outer ** 2, candidate))
        angle = rng.uniform(-np.pi, np.pi, candidate)
        keep = np.ones(candidate, dtype=bool)
        if missing_sector is not None:
            start, end = missing_sector
            keep &= ~((angle >= start) & (angle <= end))
        x = radius[keep] * np.cos(angle[keep])
        y = radius[keep] * np.sin(angle[keep])
        take = min(remaining, x.size)
        accepted_x.append(x[:take])
        accepted_y.append(y[:take])
        remaining -= take
    return np.concatenate(accepted_x), np.concatenate(accepted_y)


def harmonic_one_form(x: np.ndarray, y: np.ndarray, amplitude: float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the annular harmonic field amplitude*dtheta."""

    radius_squared = np.square(x) + np.square(y)
    return -amplitude * y / radius_squared, amplitude * x / radius_squared


# -----------------------------------------------------------------------------
# Experiment 5.1: fractional relaxation and graded temporal knots
# -----------------------------------------------------------------------------


def solve_fractional_relaxation(n_basis: int, alpha: float, reaction: float,
                                exponent: float, final_time: float = 1.0) -> dict[str, np.ndarray | float | int]:
    """Solve D_C^alpha y + reaction*y = 0, y(0)=1 by spline collocation."""

    degree = 3
    if not np.isfinite(final_time) or final_time <= 0:
        raise ValueError("final_time must be finite and positive")
    knots = clamped_breaks(n_basis, degree, exponent=exponent, interval=(0.0, final_time))
    collocation = greville_abscissae(knots, degree)
    basis = spline_design(collocation, knots, degree)
    caputo = caputo_basis_design(collocation, knots, degree, alpha)
    system = caputo + reaction * basis
    rhs = np.zeros(n_basis)
    system[0, :] = basis[0, :]
    rhs[0] = 1.0

    start = time.perf_counter()
    coefficients = np.linalg.solve(system, rhs)
    solve_time = time.perf_counter() - start

    evaluation = np.linspace(0.0, final_time, 1401)
    approximation = spline_design(evaluation, knots, degree) @ coefficients
    reference = mittag_leffler(alpha, -reaction * evaluation ** alpha)
    error = approximation - reference
    return {
        "n_basis": n_basis,
        "n_elements": n_basis - degree,
        "knots": knots,
        "evaluation": evaluation,
        "approximation": approximation,
        "reference": reference,
        "l2_error": normalized_l2(error, reference, evaluation),
        "linf_error": float(np.max(np.abs(error))),
        "condition_number": float(np.linalg.cond(system)),
        "solve_time_seconds": float(solve_time),
    }


def experiment_5_1(config: ExperimentConfig) -> pd.DataFrame:
    """Run the special-function verification and temporal convergence study."""

    records: list[dict[str, float | int | str]] = []
    solutions: dict[str, dict[str, np.ndarray | float | int]] = {}
    strategies = {
        "Uniform knots": 1.0,
        "Graded knots": 1.0 / config.relaxation_alpha,
    }

    for strategy, exponent in strategies.items():
        strategy_results = []
        for n_basis in config.relaxation_bases:
            result = solve_fractional_relaxation(
                n_basis,
                config.relaxation_alpha,
                config.relaxation_lambda,
                exponent,
                config.relaxation_final_time,
            )
            strategy_results.append(result)
            solutions[f"{strategy}-{n_basis}"] = result

        l2_rates = observed_rates(
            [float(result["l2_error"]) for result in strategy_results],
            [int(result["n_elements"]) for result in strategy_results],
        )
        linf_rates = observed_rates(
            [float(result["linf_error"]) for result in strategy_results],
            [int(result["n_elements"]) for result in strategy_results],
        )
        for result, l2_rate, linf_rate in zip(strategy_results, l2_rates, linf_rates):
            records.append(
                {
                    "Strategy": strategy,
                    "Basis functions": int(result["n_basis"]),
                    "Elements": int(result["n_elements"]),
                    "Relative L2 error": float(result["l2_error"]),
                    "Observed L2 rate": l2_rate,
                    "L-infinity error": float(result["linf_error"]),
                    "Observed L-infinity rate": linf_rate,
                    "Condition number": float(result["condition_number"]),
                    "Solve time (s)": float(result["solve_time_seconds"]),
                }
            )

    table = pd.DataFrame.from_records(records)
    table.to_csv(SECTION_DIRS["5.1"] / "Table_1_temporal_convergence.csv", index=False)

    finest_uniform = solutions[f"Uniform knots-{config.relaxation_bases[-1]}"]
    finest_graded = solutions[f"Graded knots-{config.relaxation_bases[-1]}"]
    x = np.asarray(finest_uniform["evaluation"])
    reference = np.asarray(finest_uniform["reference"])
    np.savez_compressed(
        SECTION_DIRS["5.1"] / "curvas_malla_fina.npz",
        tiempo=x, referencia=reference,
        uniforme=finest_uniform["approximation"], graduada=finest_graded["approximation"],
        nudos_uniformes=finest_uniform["knots"], nudos_graduados=finest_graded["knots"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.85))
    axes[0].plot(x, reference, linewidth=1.8, label="Mittag-Leffler reference")
    axes[0].plot(x, np.asarray(finest_uniform["approximation"]), "--", linewidth=1.2,
                 label="Uniform-knot spline")
    axes[0].plot(x, np.asarray(finest_graded["approximation"]), ":", linewidth=1.5,
                 label="Graded-knot spline")
    axes[0].set_xlabel("Time, t")
    axes[0].set_ylabel("Relaxation amplitude")
    axes[0].set_title(f"Fractional relaxation, α = {config.relaxation_alpha:.2f}")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].semilogy(x[1:], np.abs(np.asarray(finest_uniform["approximation"])[1:] - reference[1:]),
                     "--", linewidth=1.3, label="Uniform knots")
    axes[1].semilogy(x[1:], np.abs(np.asarray(finest_graded["approximation"])[1:] - reference[1:]),
                     linewidth=1.4, label="Graded knots")
    axes[1].set_xlabel("Time, t")
    axes[1].set_ylabel("Absolute error")
    axes[1].set_title("Resolution of the initial singular layer")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "5.1", "Figure_1_relaxation_comparison")

    fig, ax = plt.subplots(figsize=(4.5, 3.15))
    for strategy in strategies:
        subset = table[table["Strategy"] == strategy]
        ax.loglog(subset["Elements"], subset["Relative L2 error"], "o-", label=f"{strategy}: L2")
        ax.loglog(subset["Elements"], subset["L-infinity error"], "s--", label=f"{strategy}: L∞")
    ax.set_xlabel("Number of temporal elements")
    ax.set_ylabel("Relative or maximum error")
    ax.set_title("Convergence under uniform and graded refinement")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save_figure(fig, "5.1", "Figure_2_temporal_convergence")

    return table


# -----------------------------------------------------------------------------
# Experiment 5.2: cohomological circulation preservation on an annulus
# -----------------------------------------------------------------------------


def solve_annular_field(n_basis: int, config: ExperimentConfig, constrained: bool,
                        sample_seed: int) -> dict[str, object]:
    """Approximate a harmonic annular field with optional cycle constraint."""

    rng = np.random.default_rng(sample_seed)
    amplitude = float(
        mittag_leffler(
            config.annulus_alpha,
            -config.annulus_decay * config.annulus_time ** config.annulus_alpha,
        )
    )

    # A deliberately incomplete angular window emulates complex-domain sampling.
    x_data, y_data = annulus_points(
        920,
        config.annulus_inner_radius,
        config.annulus_outer_radius,
        rng,
        missing_sector=(-0.33, 0.60),
    )
    u_exact, v_exact = harmonic_one_form(x_data, y_data, amplitude)

    # Independent Gaussian perturbations share a scalar standard deviation.
    noise_scale = 0.012 * np.sqrt(np.mean(np.square(np.r_[u_exact, v_exact])))
    u_data = u_exact + rng.normal(0.0, noise_scale, x_data.size)
    v_data = v_exact + rng.normal(0.0, noise_scale, x_data.size)

    basis = tensor_basis(x_data, y_data, n_basis)
    dx_basis = tensor_basis(x_data, y_data, n_basis, derivative_x=1)
    dy_basis = tensor_basis(x_data, y_data, n_basis, derivative_y=1)
    m = basis.shape[1]

    data_rhs = np.r_[u_data, v_data]

    # Local regularization controls differential residuals but cannot determine
    # the global cohomology class of the annular one-form. The topology-aware
    # trial space therefore adds an explicit harmonic representative of H^1.
    # This basis enrichment is paired with the cycle constraint below; it is not
    # available to the metric-only formulation.
    if constrained:
        harmonic_u_data, harmonic_v_data = harmonic_one_form(
            x_data, y_data, amplitude=1.0
        )
        data_matrix = np.block(
            [
                [basis, np.zeros_like(basis), harmonic_u_data[:, None]],
                [np.zeros_like(basis), basis, harmonic_v_data[:, None]],
            ]
        )
        divergence = np.c_[dx_basis, dy_basis, np.zeros(x_data.size)]
        curl = np.c_[-dy_basis, dx_basis, np.zeros(x_data.size)]
    else:
        data_matrix = np.block(
            [[basis, np.zeros_like(basis)], [np.zeros_like(basis), basis]]
        )
        divergence = np.c_[dx_basis, dy_basis]
        curl = np.c_[-dy_basis, dx_basis]

    hodge_weight = 0.020
    ridge_weight = 2.5e-5
    normal = data_matrix.T @ data_matrix
    normal += hodge_weight * (divergence.T @ divergence + curl.T @ curl)
    ridge_diagonal = np.ones(normal.shape[0])
    if constrained:
        ridge_diagonal[-1] = 1.0e-4  # do not suppress the harmonic cohomology mode
    normal += ridge_weight * np.diag(ridge_diagonal)
    rhs = data_matrix.T @ data_rhs

    theta = np.linspace(0.0, 2.0 * np.pi, 900, endpoint=False)
    cycle_x = config.annulus_cycle_radius * np.cos(theta)
    cycle_y = config.annulus_cycle_radius * np.sin(theta)
    cycle_basis = tensor_basis(cycle_x, cycle_y, n_basis)
    dtheta = 2.0 * np.pi / theta.size
    dx_line = -config.annulus_cycle_radius * np.sin(theta) * dtheta
    dy_line = config.annulus_cycle_radius * np.cos(theta) * dtheta
    local_cycle_row = np.r_[dx_line @ cycle_basis, dy_line @ cycle_basis]
    if constrained:
        cycle_row = np.r_[local_cycle_row, 2.0 * np.pi][None, :]
    else:
        cycle_row = local_cycle_row[None, :]
    target_circulation = 2.0 * np.pi * amplitude

    start = time.perf_counter()
    if constrained:
        kkt = np.block(
            [[normal, cycle_row.T], [cycle_row, np.zeros((1, 1))]]
        )
        solution = np.linalg.solve(kkt, np.r_[rhs, target_circulation])[:-1]
        condition = float(np.linalg.cond(kkt))
    else:
        solution = np.linalg.solve(normal, rhs)
        condition = float(np.linalg.cond(normal))
    solve_time = time.perf_counter() - start

    # Evaluation on a regular annular mask.
    coordinate = np.linspace(-1.0, 1.0, 84)
    xx, yy = np.meshgrid(coordinate, coordinate)
    rr = np.sqrt(xx ** 2 + yy ** 2)
    mask = (rr >= config.annulus_inner_radius) & (rr <= config.annulus_outer_radius)
    x_eval, y_eval = xx[mask], yy[mask]
    b_eval = tensor_basis(x_eval, y_eval, n_basis)
    dx_eval = tensor_basis(x_eval, y_eval, n_basis, derivative_x=1)
    dy_eval = tensor_basis(x_eval, y_eval, n_basis, derivative_y=1)
    c_u, c_v = solution[:m], solution[m:2 * m]
    u_num, v_num = b_eval @ c_u, b_eval @ c_v
    if constrained:
        harmonic_u_eval, harmonic_v_eval = harmonic_one_form(x_eval, y_eval, amplitude=1.0)
        u_num = u_num + solution[-1] * harmonic_u_eval
        v_num = v_num + solution[-1] * harmonic_v_eval
    u_ref, v_ref = harmonic_one_form(x_eval, y_eval, amplitude)

    relative_l2 = float(
        np.linalg.norm(np.r_[u_num - u_ref, v_num - v_ref])
        / np.linalg.norm(np.r_[u_ref, v_ref])
    )
    computed_circulation = float((cycle_row @ solution).item())
    circulation_residual = abs(computed_circulation - target_circulation) / abs(target_circulation)
    divergence_values = dx_eval @ c_u + dy_eval @ c_v
    curl_values = dx_eval @ c_v - dy_eval @ c_u

    return {
        "n_basis": n_basis,
        "formulation": "Topology-constrained" if constrained else "Metric-only",
        "relative_l2": relative_l2,
        "circulation": computed_circulation,
        "target_circulation": target_circulation,
        "circulation_residual": float(circulation_residual),
        "divergence_rms": float(np.sqrt(np.mean(divergence_values ** 2))),
        "curl_rms": float(np.sqrt(np.mean(curl_values ** 2))),
        "condition_number": condition,
        "solve_time_seconds": float(solve_time),
        "amplitude": amplitude,
        "solution": solution,
        "x_data": x_data,
        "y_data": y_data,
        "u_data": u_data,
        "v_data": v_data,
        "mask": mask,
        "sample_seed": sample_seed,
        "x_eval": x_eval,
        "y_eval": y_eval,
        "u_eval": u_num,
        "v_eval": v_num,
        "u_ref": u_ref,
        "v_ref": v_ref,
    }


def experiment_5_2(config: ExperimentConfig) -> pd.DataFrame:
    """Run the metric-only and topology-constrained annular field study."""

    results: list[dict[str, object]] = []
    for index, n_basis in enumerate(config.annulus_bases):
        seed = config.random_seed + 100 + index
        results.append(solve_annular_field(n_basis, config, False, seed))
        results.append(solve_annular_field(n_basis, config, True, seed))

    table = pd.DataFrame(
        [
            {
                "Formulation": result["formulation"],
                "Basis per direction": result["n_basis"],
                "Relative L2 error": result["relative_l2"],
                "Relative circulation residual": result["circulation_residual"],
                "Divergence RMS": result["divergence_rms"],
                "Curl RMS": result["curl_rms"],
                "Condition number": result["condition_number"],
                "Solve time (s)": result["solve_time_seconds"],
            }
            for result in results
        ]
    )
    table.to_csv(SECTION_DIRS["5.2"] / "Table_2_cycle_constraint_metrics.csv", index=False)

    finest_metric = next(
        result for result in results
        if result["n_basis"] == config.annulus_bases[-1] and result["formulation"] == "Metric-only"
    )
    finest_topology = next(
        result for result in results
        if result["n_basis"] == config.annulus_bases[-1]
        and result["formulation"] == "Topology-constrained"
    )
    observation_fields = ("x_data", "y_data", "u_data", "v_data", "sample_seed")
    payload = {
        f"n{record['n_basis']}_{key}": record[key]
        for record in results if record["formulation"] == "Metric-only"
        for key in observation_fields
    }
    for key in ("mask", "x_eval", "y_eval", "u_ref", "v_ref"):
        payload[key] = finest_metric[key]
    for branch, record in (("local", finest_metric), ("enriquecida", finest_topology)):
        for key in ("solution", "u_eval", "v_eval"):
            payload[f"{branch}_{key}"] = record[key]
    np.savez_compressed(SECTION_DIRS["5.2"] / "muestreo_y_campos.npz", **payload)


    fig, axes = plt.subplots(
        1, 3, figsize=(8.40, 2.70), sharex=True, sharey=True, constrained_layout=True
    )
    for ax, title, result in zip(
        axes,
        ("Exact", "Metric-only", "Topology-constrained"),
        (
            {
                "x_eval": finest_metric["x_eval"],
                "y_eval": finest_metric["y_eval"],
                "u_eval": finest_metric["u_ref"],
                "v_eval": finest_metric["v_ref"],
            },
            finest_metric,
            finest_topology,
        ),
    ):
        x_values = np.asarray(result["x_eval"])
        y_values = np.asarray(result["y_eval"])
        u_values = np.asarray(result["u_eval"])
        v_values = np.asarray(result["v_eval"])
        stride = max(1, x_values.size // 430)
        magnitude = np.sqrt(u_values ** 2 + v_values ** 2)
        scatter = ax.scatter(x_values, y_values, c=magnitude, s=4.0, rasterized=True)
        ax.quiver(
            x_values[::stride], y_values[::stride], u_values[::stride], v_values[::stride],
            angles="xy", scale_units="xy", scale=9.0, width=0.0032,
        )
        inner = plt.Circle((0, 0), config.annulus_inner_radius, fill=False, linewidth=0.8)
        outer = plt.Circle((0, 0), config.annulus_outer_radius, fill=False, linewidth=0.8)
        ax.add_patch(inner)
        ax.add_patch(outer)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    colorbar = fig.colorbar(
        scatter,
        ax=axes.ravel().tolist(),
        shrink=0.82,
        aspect=24,
        pad=0.015,
    )
    colorbar.set_label("Field magnitude")
    save_figure(fig, "5.2", "Figure_3_annular_vector_fields")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
    for formulation, marker in (("Metric-only", "o"), ("Topology-constrained", "s")):
        subset = table[table["Formulation"] == formulation]
        axes[0].semilogy(
            subset["Basis per direction"], subset["Relative L2 error"], marker + "-",
            label=formulation,
        )
        axes[1].semilogy(
            subset["Basis per direction"], subset["Relative circulation residual"], marker + "-",
            label=formulation,
        )
    axes[0].set_xlabel("Basis functions per direction")
    axes[0].set_ylabel("Relative L2 error")
    axes[0].set_title("Metric convergence")
    axes[1].set_xlabel("Basis functions per direction")
    axes[1].set_ylabel("Relative circulation residual")
    axes[1].set_title("Cohomological cycle preservation")
    for ax in axes:
        ax.grid(alpha=0.25, which="both")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "5.2", "Figure_4_circulation_trajectory")

    return table


# -----------------------------------------------------------------------------
# Experiment 5.3: topology-aware scalar reconstruction
# -----------------------------------------------------------------------------


def normalized_field(field: np.ndarray) -> np.ndarray:
    """Map a scalar field to [0,1] without modifying its shape."""

    minimum = float(np.nanmin(field))
    maximum = float(np.nanmax(field))
    if maximum - minimum <= np.finfo(float).eps:
        return np.zeros_like(field)
    return (field - minimum) / (maximum - minimum)


def betti_numbers(binary: np.ndarray) -> tuple[int, int]:
    """Compute beta_0 and beta_1 for a planar binary cubical complex."""

    components = int(label(binary, connectivity=1).max())
    euler = int(euler_number(binary, connectivity=1))
    holes = max(0, components - euler)
    return components, holes


def betti_trajectory(field: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Betti numbers of superlevel sets across normalized thresholds."""

    normalized = normalized_field(field)
    beta0, beta1 = [], []
    for level_value in levels:
        b0, b1 = betti_numbers(normalized >= level_value)
        beta0.append(b0)
        beta1.append(b1)
    return np.asarray(beta0, dtype=float), np.asarray(beta1, dtype=float)


def zero_dimensional_persistence(field: np.ndarray) -> np.ndarray:
    """Compute H0 persistence of a superlevel cubical filtration by union-find.

    Returned coordinates use an increasing filtration parameter f=1-value, so
    every point has birth <= death and can be compared by a standard
    Wasserstein matching.
    """

    values = normalized_field(field)
    rows, columns = values.shape
    flat_values = values.ravel()
    order = np.argsort(flat_values)[::-1]
    parent = np.arange(flat_values.size)
    birth_value = flat_values.copy()
    active = np.zeros(flat_values.size, dtype=bool)
    diagram: list[tuple[float, float]] = []

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int, merge_value: float) -> None:
        root_first, root_second = find(first), find(second)
        if root_first == root_second:
            return
        # Elder rule: the component born at the higher superlevel survives.
        if birth_value[root_first] >= birth_value[root_second]:
            elder, younger = root_first, root_second
        else:
            elder, younger = root_second, root_first
        diagram.append((1.0 - birth_value[younger], 1.0 - merge_value))
        parent[younger] = elder

    for index in order:
        active[index] = True
        row, column = divmod(int(index), columns)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, column + dc
            if 0 <= nr < rows and 0 <= nc < columns:
                neighbor = nr * columns + nc
                if active[neighbor]:
                    union(int(index), int(neighbor), flat_values[index])

    roots = {find(int(index)) for index in np.flatnonzero(active)}
    for root in roots:
        diagram.append((1.0 - birth_value[root], 1.0))
    output = np.asarray(diagram, dtype=float)
    persistence = output[:, 1] - output[:, 0]
    return output[persistence > 1.0e-6]


def one_dimensional_persistence(field: np.ndarray, number_of_levels: int = 101) -> np.ndarray:
    """Approximate H1 persistence by tracking holes in superlevel-set complements.

    In two dimensions, every hole of a superlevel set is a connected complement
    component that does not meet the image boundary. Components are matched by
    maximal pixel overlap between adjacent thresholds. This directly implements
    the cubical-topology diagnostic needed by the experiment without depending
    on platform-specific binary extensions.
    """

    normalized = normalized_field(field)
    levels = np.linspace(0.995, 0.005, number_of_levels)
    active_features: dict[int, dict[str, object]] = {}
    next_identifier = 0
    completed: list[tuple[float, float]] = []

    previous_labels = np.zeros_like(normalized, dtype=int)
    previous_map: dict[int, int] = {}

    for threshold in levels:
        foreground = normalized >= threshold
        complement_labels = label(~foreground, connectivity=1)
        boundary_labels = set(np.unique(np.r_[
            complement_labels[0, :], complement_labels[-1, :],
            complement_labels[:, 0], complement_labels[:, -1],
        ]).tolist())
        hole_labels = [
            int(value) for value in np.unique(complement_labels)
            if value != 0 and int(value) not in boundary_labels
        ]

        current_map: dict[int, int] = {}
        used_previous_features: set[int] = set()
        for hole_label in hole_labels:
            mask = complement_labels == hole_label
            overlapping_previous_labels, counts = np.unique(previous_labels[mask], return_counts=True)
            candidates: list[tuple[int, int]] = []
            for previous_label, count in zip(overlapping_previous_labels, counts):
                if int(previous_label) in previous_map:
                    candidates.append((int(count), previous_map[int(previous_label)]))
            candidates.sort(reverse=True)
            feature_identifier: int | None = None
            for _, candidate in candidates:
                if candidate not in used_previous_features:
                    feature_identifier = candidate
                    break
            if feature_identifier is None:
                feature_identifier = next_identifier
                active_features[feature_identifier] = {
                    "birth_threshold": float(threshold),
                    "last_threshold": float(threshold),
                }
                next_identifier += 1
            else:
                active_features[feature_identifier]["last_threshold"] = float(threshold)
            current_map[hole_label] = feature_identifier
            used_previous_features.add(feature_identifier)

        previous_features = set(previous_map.values())
        disappeared = previous_features - set(current_map.values())
        for identifier in disappeared:
            feature = active_features.pop(identifier, None)
            if feature is None:
                continue
            birth = float(feature["birth_threshold"])
            death = float(feature["last_threshold"])
            completed.append((1.0 - birth, 1.0 - death))

        previous_labels = complement_labels
        previous_map = current_map

    for feature in active_features.values():
        birth = float(feature["birth_threshold"])
        completed.append((1.0 - birth, 1.0))

    if not completed:
        return np.empty((0, 2), dtype=float)
    output = np.asarray(completed, dtype=float)
    persistence = output[:, 1] - output[:, 0]
    return output[persistence > 0.012]


def persistence_diagrams(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return H0 and H1 persistence diagrams for a two-dimensional field."""

    return zero_dimensional_persistence(field), one_dimensional_persistence(field)


def wasserstein_distance(diagram_a: np.ndarray, diagram_b: np.ndarray, p: float = 2.0) -> float:
    """Compute a p-Wasserstein distance between persistence diagrams.

    The assignment matrix includes diagonal projections, following the standard
    persistence-diagram matching construction. Essential points are represented
    by their finite truncation at filtration value one, consistently across all
    fields in this controlled comparison.
    """

    a = np.asarray(diagram_a, dtype=float).reshape(-1, 2)
    b = np.asarray(diagram_b, dtype=float).reshape(-1, 2)
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 0.0

    size = n + m
    large = 1.0e6
    cost = np.full((size, size), large, dtype=float)
    if n and m:
        cost[:n, :m] = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2) ** p
    if n:
        diagonal_cost_a = (np.abs(a[:, 1] - a[:, 0]) / math.sqrt(2.0)) ** p
        for index in range(n):
            cost[index, m + index] = diagonal_cost_a[index]
    if m:
        diagonal_cost_b = (np.abs(b[:, 1] - b[:, 0]) / math.sqrt(2.0)) ** p
        for index in range(m):
            cost[n + index, index] = diagonal_cost_b[index]
    if m and n:
        cost[n:, m:] = 0.0
    elif n:
        cost[n:, m:] = 0.0
    elif m:
        cost[n:, m:] = 0.0

    rows, columns = linear_sum_assignment(cost)
    return float(np.sum(cost[rows, columns]) ** (1.0 / p))


def ring_field(x: np.ndarray, y: np.ndarray, amplitude: float) -> np.ndarray:
    """Construct a smooth annular benchmark with one persistent central hole."""

    radius = np.sqrt(x ** 2 + y ** 2)
    primary_ring = np.exp(-((radius - 0.58) / 0.095) ** 2)
    weak_angular_mode = 1.0 + 0.055 * np.cos(3.0 * np.arctan2(y, x))
    return amplitude * primary_ring * weak_angular_mode


def reconstruction_system(config: ExperimentConfig) -> dict[str, object]:
    """Create the noisy training/validation problem used by Experiment 5.3."""

    rng = np.random.default_rng(config.random_seed + 300)
    grid = np.linspace(-1.0, 1.0, config.reconstruction_grid)
    xx, yy = np.meshgrid(grid, grid)
    amplitude = float(
        mittag_leffler(
            config.reconstruction_alpha,
            -config.reconstruction_decay * config.reconstruction_time ** config.reconstruction_alpha,
        )
    )
    clean = ring_field(xx, yy, amplitude)
    noise_sigma = config.reconstruction_noise_fraction * float(np.max(clean))
    noisy = clean + rng.normal(0.0, noise_sigma, clean.shape)

    flat_indices = np.arange(clean.size)
    rng.shuffle(flat_indices)
    observations = int(round(config.reconstruction_observation_fraction * clean.size))
    observed = flat_indices[:observations]
    validation_count = max(80, int(0.22 * observations))
    validation = observed[:validation_count]
    training = observed[validation_count:]

    x_flat, y_flat = xx.ravel(), yy.ravel()
    basis_all = tensor_basis(x_flat, y_flat, config.reconstruction_basis)
    basis_train = basis_all[training]
    basis_validation = basis_all[validation]
    y_train = noisy.ravel()[training]
    y_validation = noisy.ravel()[validation]

    # A second-difference coefficient penalty acts as a spline roughness prior.
    n = config.reconstruction_basis
    second = np.zeros((n - 2, n))
    for row in range(n - 2):
        second[row, row:row + 3] = (1.0, -2.0, 1.0)
    penalty = np.vstack([np.kron(second, np.eye(n)), np.kron(np.eye(n), second)])

    # Three annular moments encode the intended empty core, high ring, and
    # vanishing exterior. They do not prescribe pointwise values.
    radii = (0.18, 0.58, 0.95)
    targets = (0.0, amplitude, 0.0)
    constraint_rows: list[np.ndarray] = []
    for radius in radii:
        theta = np.linspace(0.0, 2.0 * np.pi, 520, endpoint=False)
        xb, yb = radius * np.cos(theta), radius * np.sin(theta)
        constraint_rows.append(np.mean(tensor_basis(xb, yb, n), axis=0))
    constraints = np.vstack(constraint_rows)

    return {
        "grid": grid,
        "xx": xx,
        "yy": yy,
        "clean": clean,
        "noisy": noisy,
        "observed_indices": observed,
        "training_indices": training,
        "validation_indices": validation,
        "amplitude": amplitude,
        "basis_all": basis_all,
        "basis_train": basis_train,
        "basis_validation": basis_validation,
        "y_train": y_train,
        "y_validation": y_validation,
        "penalty": penalty,
        "constraints": constraints,
        "constraint_targets": np.asarray(targets, dtype=float),
    }


def fit_reconstruction(system: dict[str, object], regularization: float,
                       constrained: bool) -> tuple[np.ndarray, float]:
    """Fit a regularized tensor B-spline field with optional moment constraints."""

    basis_train = np.asarray(system["basis_train"])
    y_train = np.asarray(system["y_train"])
    penalty = np.asarray(system["penalty"])
    normal = basis_train.T @ basis_train + regularization * (penalty.T @ penalty)
    normal += 1.0e-9 * np.eye(normal.shape[0])
    rhs = basis_train.T @ y_train

    start = time.perf_counter()
    if constrained:
        constraints = np.asarray(system["constraints"])
        targets = np.asarray(system["constraint_targets"])
        kkt = np.block(
            [[normal, constraints.T], [constraints, np.zeros((constraints.shape[0], constraints.shape[0]))]]
        )
        coefficients = np.linalg.solve(kkt, np.r_[rhs, targets])[:normal.shape[0]]
    else:
        coefficients = np.linalg.solve(normal, rhs)
    solve_time = time.perf_counter() - start
    return coefficients, float(solve_time)


def reconstruction_metrics(field: np.ndarray, clean: np.ndarray,
                           validation_prediction: np.ndarray,
                           validation_values: np.ndarray,
                           reference_diagrams: tuple[np.ndarray, np.ndarray],
                           levels: np.ndarray) -> dict[str, float | int]:
    """Evaluate metric and topological fidelity of a reconstructed field."""

    amplitude = max(float(np.max(clean)), np.finfo(float).eps)
    validation_rmse = float(np.sqrt(np.mean((validation_prediction - validation_values) ** 2)) / amplitude)
    clean_rmse = float(np.sqrt(np.mean((field - clean) ** 2)) / amplitude)
    data_range = max(float(np.max(clean) - np.min(clean)), np.finfo(float).eps)
    ssim = float(structural_similarity(clean, field, data_range=data_range))

    diagrams = persistence_diagrams(field)
    w0 = wasserstein_distance(reference_diagrams[0], diagrams[0])
    w1 = wasserstein_distance(reference_diagrams[1], diagrams[1])
    exact_beta0, exact_beta1 = betti_trajectory(clean, levels)
    beta0, beta1 = betti_trajectory(field, levels)
    mismatch = float(np.mean(np.abs(beta0 - exact_beta0) + np.abs(beta1 - exact_beta1)))
    exact_fraction = float(np.mean((beta0 == exact_beta0) & (beta1 == exact_beta1)))

    persistence_cutoff = 0.035
    h0_features = int(np.sum((diagrams[0][:, 1] - diagrams[0][:, 0]) >= persistence_cutoff))
    h1_features = int(np.sum((diagrams[1][:, 1] - diagrams[1][:, 0]) >= persistence_cutoff))
    return {
        "Validation RMSE / amplitude": validation_rmse,
        "Clean-field RMSE / amplitude": clean_rmse,
        "SSIM": ssim,
        "Wasserstein H0": w0,
        "Wasserstein H1": w1,
        "Mean Betti mismatch": mismatch,
        "Exact Betti fraction": exact_fraction,
        "Persistent H0 features": h0_features,
        "Persistent H1 features": h1_features,
    }


def minmax(values: np.ndarray) -> np.ndarray:
    """Normalize a finite vector to [0,1]."""

    minimum, maximum = float(np.min(values)), float(np.max(values))
    if maximum - minimum < 1.0e-14:
        return np.zeros_like(values)
    return (values - minimum) / (maximum - minimum)


def experiment_5_3(config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run validation-only and topology-aware reconstruction selection."""

    system = reconstruction_system(config)
    clean = np.asarray(system["clean"])
    noisy = np.asarray(system["noisy"])
    reference_diagrams = persistence_diagrams(clean)
    levels = np.linspace(0.12, 0.92, 35)
    lambdas = np.logspace(-6, 2, 13)

    candidate_records: list[dict[str, float | int]] = []
    candidate_fields: list[np.ndarray] = []
    candidate_diagrams: list[tuple[np.ndarray, np.ndarray]] = []
    candidate_coefficients: list[np.ndarray] = []
    for regularization in lambdas:
        coefficients, solve_time = fit_reconstruction(system, float(regularization), constrained=True)
        field = (np.asarray(system["basis_all"]) @ coefficients).reshape(clean.shape)
        validation_prediction = np.asarray(system["basis_validation"]) @ coefficients
        metrics = reconstruction_metrics(
            field,
            clean,
            validation_prediction,
            np.asarray(system["y_validation"]),
            reference_diagrams,
            levels,
        )
        candidate_records.append(
            {
                "Regularization lambda": float(regularization),
                **metrics,
                "Solve time (s)": solve_time,
            }
        )
        candidate_fields.append(field)
        candidate_diagrams.append(persistence_diagrams(field))
        candidate_coefficients.append(coefficients)

    candidates = pd.DataFrame(candidate_records)
    candidates["Composite score"] = (
        0.35 * minmax(candidates["Validation RMSE / amplitude"].to_numpy())
        + 0.20 * minmax(candidates["Wasserstein H0"].to_numpy())
        + 0.30 * minmax(candidates["Wasserstein H1"].to_numpy())
        + 0.15 * minmax(candidates["Mean Betti mismatch"].to_numpy())
    )
    topology_index = int(candidates["Composite score"].idxmin())
    topology_lambda = float(candidates.loc[topology_index, "Regularization lambda"])
    topology_field = candidate_fields[topology_index]
    topology_diagrams = candidate_diagrams[topology_index]

    # Metric-only selection uses the same regularization grid but no structural
    # moment constraints and chooses the smallest validation error.
    metric_records: list[dict[str, object]] = []
    metric_fields: list[np.ndarray] = []
    metric_diagrams: list[tuple[np.ndarray, np.ndarray]] = []
    for regularization in lambdas:
        coefficients, solve_time = fit_reconstruction(system, float(regularization), constrained=False)
        field = (np.asarray(system["basis_all"]) @ coefficients).reshape(clean.shape)
        validation_prediction = np.asarray(system["basis_validation"]) @ coefficients
        metrics = reconstruction_metrics(
            field,
            clean,
            validation_prediction,
            np.asarray(system["y_validation"]),
            reference_diagrams,
            levels,
        )
        metric_records.append(
            {
                "Regularization lambda": float(regularization),
                **metrics,
                "Solve time (s)": solve_time,
            }
        )
        metric_fields.append(field)
        metric_diagrams.append(persistence_diagrams(field))
    metric_candidates = pd.DataFrame(metric_records)
    metric_index = int(metric_candidates["Validation RMSE / amplitude"].idxmin())
    metric_lambda = float(metric_candidates.loc[metric_index, "Regularization lambda"])
    metric_field = metric_fields[metric_index]
    metric_diagrams_selected = metric_diagrams[metric_index]

    comparison = pd.DataFrame(
        [
            {
                "Method": "Metric-only selection",
                "Regularization lambda": metric_lambda,
                **{
                    key: metric_candidates.loc[metric_index, key]
                    for key in metric_candidates.columns
                    if key not in {"Regularization lambda", "Solve time (s)"}
                },
            },
            {
                "Method": "Topology-aware selection",
                "Regularization lambda": topology_lambda,
                **{
                    key: candidates.loc[topology_index, key]
                    for key in candidates.columns
                    if key not in {"Regularization lambda", "Solve time (s)", "Composite score"}
                },
            },
        ]
    )

    comparison.to_csv(SECTION_DIRS["5.3"] / "Table_3_topological_diagnostics.csv", index=False)
    candidates.to_csv(SECTION_DIRS["5.3"] / "Table_4_topology_candidate_selection.csv", index=False)
    np.savez_compressed(
        SECTION_DIRS["5.3"] / "campos_y_particion.npz",
        x=system["xx"], y=system["yy"], referencia=clean, con_ruido=noisy,
        entrenamiento=system["training_indices"], validacion=system["validation_indices"],
        observaciones=system["observed_indices"], lambdas=lambdas, umbrales=levels,
        campo_metrico=metric_field, campo_topologico=topology_field,
        candidatos_metricos=np.stack(metric_fields), candidatos_topologicos=np.stack(candidate_fields),
    )

    fig, axes = plt.subplots(
        1, 4, figsize=(8.20, 2.55), sharex=True, sharey=True, constrained_layout=True
    )
    fields = (clean, noisy, metric_field, topology_field)
    titles = ("Exact", "Noisy", "Metric-only", "Topology-aware")
    vmin, vmax = float(np.min(clean)), float(np.max(clean))
    image = None
    for ax, field, title in zip(axes, fields, titles):
        image = ax.imshow(field, origin="lower", extent=(-1, 1, -1, 1), vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_aspect("equal")
    axes[0].set_ylabel("y")
    colorbar = fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        shrink=0.82,
        aspect=24,
        pad=0.015,
    )
    colorbar.set_label("Amplitude")
    save_figure(fig, "5.3", "Figure_5_topological_reconstructions")

    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.15), sharex=True, sharey=True)
    diagrams_to_plot = (
        (reference_diagrams, "Exact field"),
        (metric_diagrams_selected, "Metric-only"),
        (topology_diagrams, "Topology-aware"),
    )
    for column, (diagrams, title) in enumerate(diagrams_to_plot):
        for row, dimension in enumerate((0, 1)):
            ax = axes[row, column]
            diagram = diagrams[dimension]
            ax.plot([0, 1], [0, 1], "--", linewidth=0.8)
            if len(diagram):
                persistence = diagram[:, 1] - diagram[:, 0]
                keep = persistence >= 0.012
                ax.scatter(diagram[keep, 0], diagram[keep, 1], s=13)
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)
            ax.set_aspect("equal")
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(f"H{dimension} death")
            if row == 1:
                ax.set_xlabel("Birth")
    fig.tight_layout()
    save_figure(fig, "5.3", "Figure_6_persistence_diagrams")

    exact_b0, exact_b1 = betti_trajectory(clean, levels)
    metric_b0, metric_b1 = betti_trajectory(metric_field, levels)
    topology_b0, topology_b1 = betti_trajectory(topology_field, levels)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
    for values, label_text, linestyle in (
        (exact_b0, "Exact", "-"),
        (metric_b0, "Metric-only", "--"),
        (topology_b0, "Topology-aware", ":"),
    ):
        axes[0].plot(levels, values, linestyle, linewidth=1.6, label=label_text)
    for values, label_text, linestyle in (
        (exact_b1, "Exact", "-"),
        (metric_b1, "Metric-only", "--"),
        (topology_b1, "Topology-aware", ":"),
    ):
        axes[1].plot(levels, values, linestyle, linewidth=1.6, label=label_text)
    axes[0].set_title("Connected-component trajectory")
    axes[0].set_ylabel("Betti number β₀")
    axes[1].set_title("Hole trajectory")
    axes[1].set_ylabel("Betti number β₁")
    for ax in axes:
        ax.set_xlabel("Normalized superlevel threshold")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    save_figure(fig, "5.3", "Figure_7_betti_trajectories")

    return comparison, candidates


# -----------------------------------------------------------------------------
# Documentation and execution
# -----------------------------------------------------------------------------


def write_metadata(config: ExperimentConfig, tables: dict[str, pd.DataFrame]) -> None:
    """Record the configuration and versions used by the primary studies."""

    metadata = {
        "configuration": asdict(config),
        "python": sys.version,
        "platform": sys.platform,
        "package_versions": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "matplotlib", "scikit-image")
        },
        "synthetic_data": True,
        "study_1": {"grading": 1 / config.relaxation_alpha, "quadrature_nodes": 44,
                    "evaluation_points": 1401},
        "study_2": {"sector_radians": [-0.33, 0.60], "observations_per_fit": 920,
                    "seed_start": config.random_seed + 100},
        "study_3": {"seed": config.random_seed + 300, "distance_power": 2,
                    "distance_ground_norm": "Euclidean", "hole_tracking_levels": 101},
        "row_counts": {name: int(len(table)) for name, table in tables.items()},
    }
    (RESULTS / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def main(output_directory: Path = RESULTS) -> None:
    """Reproduce the primary studies in the requested directory."""
    configure_output(output_directory)
    start = time.perf_counter()
    table_1 = experiment_5_1(CONFIG)
    table_2 = experiment_5_2(CONFIG)
    table_3, table_4 = experiment_5_3(CONFIG)
    write_metadata(
        CONFIG,
        {
            "Table 1": table_1,
            "Table 2": table_2,
            "Table 3": table_3,
            "Table 4": table_4,
        },
    )
    elapsed = time.perf_counter() - start
    print(f"All experiments completed in {elapsed:.2f} seconds.")
    print(f"Results directory: {RESULTS}")
    print("\nTable 1 — finest-mesh rows")
    print(table_1.groupby("Strategy", sort=False).tail(1).to_string(index=False))
    print("\nTable 2 — finest-basis rows")
    print(table_2.groupby("Formulation", sort=False).tail(1).to_string(index=False))
    print("\nTable 3 — selected reconstructions")
    print(table_3.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the three principal studies of the chapter.")
    parser.add_argument("--salida", type=Path, default=RESULTS)
    main(parser.parse_args().salida)

"""Solver-ready nondimensional electrolyte PDE with Bernstein properties.

This module is the property-parameterization layer above electrolyte_mol.py.
It does not load a dataset and does not contain CNN or PINN code.

The nondimensional equations are

    c_tau + j_x = 0,
    j = q + c v,
    q = -d(c) alpha(c) c_x + t_plus(c) iota,
    q_x + v_x / V(c) = 0.

The differential state is cell-average concentration. The conservative
method-of-lines operator in electrolyte_mol.py reconstructs q and v
algebraically and supplies dc/dtau to a stiff BDF or Radau solver.

The cubic Bernstein coefficients used here are unit-interval coefficients,
matching the current project sampling and PINN convention:

    log D(C) = log D_min
               + Bernstein_D(u) * (log D_max - log D_min)

    t_plus(C) = t_min
                + Bernstein_t(u) * (t_max - t_min)

where u = (C - C_min) / (C_max - C_min).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from electrolyte_mol import (
    ElectrolyteProperties,
    MOLConfig,
    NondimensionalElectrolyteMOL,
    PhysicalScales,
    constant_current,
)


FloatArray = NDArray[np.float64]
ExtrapolationMode = Literal["raise", "clip"]


def _float_array(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array


def _validated_cubic_coefficients(
    values: ArrayLike,
    name: str,
) -> tuple[float, float, float, float]:
    array = _float_array(values, name).reshape(-1)
    if array.size != 4:
        raise ValueError(
            f"{name} must contain four cubic Bernstein coefficients; "
            f"received {array.size}."
        )
    if np.min(array) < 0.0 or np.max(array) > 1.0:
        raise ValueError(
            f"{name} must remain in the unit interval [0, 1]; "
            f"range=[{np.min(array):.6g}, {np.max(array):.6g}]."
        )
    return tuple(float(value) for value in array)  # type: ignore[return-value]


def bernstein_basis(u: ArrayLike, degree: int = 3) -> FloatArray:
    """Evaluate every Bernstein basis function at u.

    The returned shape is shape(u) + (degree + 1,).
    """

    if degree < 0:
        raise ValueError("degree must be nonnegative.")
    u_array = _float_array(u, "u")
    columns = [
        comb(degree, k)
        * np.power(u_array, k)
        * np.power(1.0 - u_array, degree - k)
        for k in range(degree + 1)
    ]
    return np.stack(columns, axis=-1)


def bernstein_curve(coefficients: ArrayLike, u: ArrayLike) -> FloatArray:
    """Evaluate a Bernstein curve with arbitrary degree."""

    coeff = _float_array(coefficients, "coefficients").reshape(-1)
    if coeff.size == 0:
        raise ValueError("coefficients must not be empty.")
    basis = bernstein_basis(u, degree=coeff.size - 1)
    return np.asarray(basis @ coeff, dtype=np.float64)


def bernstein_curve_derivative(coefficients: ArrayLike, u: ArrayLike) -> FloatArray:
    """Evaluate the analytic derivative with respect to u."""

    coeff = _float_array(coefficients, "coefficients").reshape(-1)
    if coeff.size == 0:
        raise ValueError("coefficients must not be empty.")
    degree = coeff.size - 1
    u_array = _float_array(u, "u")
    if degree == 0:
        return np.zeros_like(u_array)
    derivative_coeff = degree * np.diff(coeff)
    return bernstein_curve(derivative_coeff, u_array)


def _concentration_coordinate(
    c_nd: ArrayLike,
    *,
    scales: PhysicalScales,
    concentration_min_mol_m3: float,
    concentration_max_mol_m3: float,
    extrapolation: ExtrapolationMode,
) -> FloatArray:
    """Convert c=C/C0 to the global Bernstein coordinate u."""

    c_array = _float_array(c_nd, "c_nd")
    concentration_phys = c_array * scales.concentration_mol_m3
    concentration_range = concentration_max_mol_m3 - concentration_min_mol_m3
    u = (concentration_phys - concentration_min_mol_m3) / concentration_range

    tolerance = 1e-12
    if extrapolation == "raise":
        if np.min(u) < -tolerance or np.max(u) > 1.0 + tolerance:
            raise ValueError(
                "Concentration left the Bernstein property domain: "
                f"C range=[{np.min(concentration_phys):.6g}, "
                f"{np.max(concentration_phys):.6g}] mol/m^3, allowed "
                f"[{concentration_min_mol_m3:.6g}, "
                f"{concentration_max_mol_m3:.6g}] mol/m^3."
            )
    elif extrapolation != "clip":
        raise ValueError("extrapolation must be 'raise' or 'clip'.")

    return np.clip(u, 0.0, 1.0)


class DensityLaw(Protocol):
    """Known density functions required by the nondimensional PDE."""

    def rho_phys(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        """Return density in kg/m^3."""

    def drho_dc(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        """Return d rho / d c, where c=C/C0."""


@dataclass(frozen=True)
class ConstantDensityLaw:
    """Known constant density, useful while building the forward model."""

    rho_kg_m3: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.rho_kg_m3) or self.rho_kg_m3 <= 0.0:
            raise ValueError("rho_kg_m3 must be finite and positive.")

    def rho_phys(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        c_array = _float_array(c_nd, "c_nd")
        return np.full_like(c_array, float(self.rho_kg_m3))

    def drho_dc(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        c_array = _float_array(c_nd, "c_nd")
        return np.zeros_like(c_array)


@dataclass(frozen=True)
class CubicBernsteinDensityLaw:
    """Optional known density curve using the project Bernstein convention."""

    coefficients_01: ArrayLike
    rho_min_kg_m3: float = 1000.0
    rho_max_kg_m3: float = 2500.0
    concentration_min_mol_m3: float = 0.0
    concentration_max_mol_m3: float = 6000.0
    extrapolation: ExtrapolationMode = "raise"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "coefficients_01",
            _validated_cubic_coefficients(
                self.coefficients_01,
                "density coefficients",
            ),
        )
        if not (
            np.isfinite(self.rho_min_kg_m3)
            and np.isfinite(self.rho_max_kg_m3)
            and 0.0 < self.rho_min_kg_m3 < self.rho_max_kg_m3
        ):
            raise ValueError(
                "Density bounds must be finite, positive, and strictly increasing."
            )
        _validate_concentration_bounds(
            self.concentration_min_mol_m3,
            self.concentration_max_mol_m3,
        )
        if self.extrapolation not in {"raise", "clip"}:
            raise ValueError("extrapolation must be 'raise' or 'clip'.")

    def _u(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        return _concentration_coordinate(
            c_nd,
            scales=scales,
            concentration_min_mol_m3=self.concentration_min_mol_m3,
            concentration_max_mol_m3=self.concentration_max_mol_m3,
            extrapolation=self.extrapolation,
        )

    def rho_phys(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        rho_unit = bernstein_curve(self.coefficients_01, self._u(c_nd, scales))
        return (
            self.rho_min_kg_m3
            + rho_unit * (self.rho_max_kg_m3 - self.rho_min_kg_m3)
        )

    def drho_dc(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        """Return d rho / d c, not d rho / d C."""

        derivative_unit = bernstein_curve_derivative(
            self.coefficients_01,
            self._u(c_nd, scales),
        )
        du_dc = (
            scales.concentration_mol_m3
            / (self.concentration_max_mol_m3 - self.concentration_min_mol_m3)
        )
        return (
            (self.rho_max_kg_m3 - self.rho_min_kg_m3)
            * derivative_unit
            * du_dc
        )


@dataclass(frozen=True)
class ScaledDerivativeDensityLaw:
    """Compatibility wrapper that scales only a density law's derivative.

    The density values are delegated unchanged. This wrapper is intended for
    explicit convention/error studies, such as reproducing the active COMSOL
    model's extra ``1/6`` factor, and should not be used silently as a physical
    density law.
    """

    base: DensityLaw
    derivative_scale: float

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.derivative_scale)
            or self.derivative_scale <= 0.0
        ):
            raise ValueError("derivative_scale must be finite and positive.")

    def rho_phys(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        return _float_array(self.base.rho_phys(c_nd, scales), "rho_phys")

    def drho_dc(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        derivative = _float_array(self.base.drho_dc(c_nd, scales), "drho_dc")
        return float(self.derivative_scale) * derivative


def _validate_concentration_bounds(
    concentration_min_mol_m3: float,
    concentration_max_mol_m3: float,
) -> None:
    if not (
        np.isfinite(concentration_min_mol_m3)
        and np.isfinite(concentration_max_mol_m3)
        and concentration_max_mol_m3 > concentration_min_mol_m3
    ):
        raise ValueError(
            "Concentration bounds must be finite and strictly increasing."
        )


@dataclass(frozen=True)
class CubicBernsteinTransport:
    """Cubic Bernstein diffusivity and transference-number functions.

    d_coefficients_01 and t_coefficients_01 are the four unit-interval
    coefficients generated by the current Hopsy sampling convention.
    """

    d_coefficients_01: ArrayLike
    t_coefficients_01: ArrayLike
    diffusivity_min_m2_s: float = 1e-12
    diffusivity_max_m2_s: float = 2e-11
    t_plus_min: float = -0.25
    t_plus_max: float = 1.0
    concentration_min_mol_m3: float = 0.0
    concentration_max_mol_m3: float = 6000.0
    extrapolation: ExtrapolationMode = "raise"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "d_coefficients_01",
            _validated_cubic_coefficients(
                self.d_coefficients_01,
                "D coefficients",
            ),
        )
        object.__setattr__(
            self,
            "t_coefficients_01",
            _validated_cubic_coefficients(
                self.t_coefficients_01,
                "t_plus coefficients",
            ),
        )
        if not (
            np.isfinite(self.diffusivity_min_m2_s)
            and np.isfinite(self.diffusivity_max_m2_s)
            and 0.0
            < self.diffusivity_min_m2_s
            < self.diffusivity_max_m2_s
        ):
            raise ValueError(
                "Diffusivity bounds must be finite, positive, and strictly increasing."
            )
        if not (
            np.isfinite(self.t_plus_min)
            and np.isfinite(self.t_plus_max)
            and self.t_plus_max > self.t_plus_min
        ):
            raise ValueError(
                "t_plus bounds must be finite and strictly increasing."
            )
        _validate_concentration_bounds(
            self.concentration_min_mol_m3,
            self.concentration_max_mol_m3,
        )
        if self.extrapolation not in {"raise", "clip"}:
            raise ValueError("extrapolation must be 'raise' or 'clip'.")

    def concentration_coordinate(
        self,
        c_nd: ArrayLike,
        scales: PhysicalScales,
    ) -> FloatArray:
        return _concentration_coordinate(
            c_nd,
            scales=scales,
            concentration_min_mol_m3=self.concentration_min_mol_m3,
            concentration_max_mol_m3=self.concentration_max_mol_m3,
            extrapolation=self.extrapolation,
        )

    def d_unit(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        """Evaluate the unit-interval Bernstein curve for log D."""

        u = self.concentration_coordinate(c_nd, scales)
        return bernstein_curve(self.d_coefficients_01, u)

    def log_d_physical(
        self,
        c_nd: ArrayLike,
        scales: PhysicalScales,
    ) -> FloatArray:
        log_min = np.log(self.diffusivity_min_m2_s)
        log_max = np.log(self.diffusivity_max_m2_s)
        return log_min + self.d_unit(c_nd, scales) * (log_max - log_min)

    def d_physical(
        self,
        c_nd: ArrayLike,
        scales: PhysicalScales,
    ) -> FloatArray:
        """Evaluate D in m^2/s."""

        return np.exp(self.log_d_physical(c_nd, scales))

    def d_hat(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        """Evaluate d=D/D_ref."""

        return self.d_physical(c_nd, scales) / scales.diffusivity_m2_s

    def t_unit(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        u = self.concentration_coordinate(c_nd, scales)
        return bernstein_curve(self.t_coefficients_01, u)

    def t_plus(self, c_nd: ArrayLike, scales: PhysicalScales) -> FloatArray:
        return self.t_plus_min + self.t_unit(c_nd, scales) * (
            self.t_plus_max - self.t_plus_min
        )

    def as_electrolyte_properties(
        self,
        density: DensityLaw,
        scales: PhysicalScales,
    ) -> ElectrolyteProperties:
        """Connect the Bernstein functions to the conservative PDE operator."""

        return ElectrolyteProperties(
            d_hat=lambda c: self.d_hat(c, scales),
            t_plus=lambda c: self.t_plus(c, scales),
            rho_phys=lambda c: density.rho_phys(c, scales),
            drho_dc=lambda c: density.drho_dc(c, scales),
        )

    def evaluate(
        self,
        c_nd: ArrayLike,
        scales: PhysicalScales | None = None,
    ) -> dict[str, FloatArray]:
        """Return property curves for inspection or plotting."""

        active_scales = PhysicalScales() if scales is None else scales
        c_array = _float_array(c_nd, "c_nd")
        return {
            "c_nd": c_array,
            "concentration_mol_m3": (
                c_array * active_scales.concentration_mol_m3
            ),
            "u": self.concentration_coordinate(c_array, active_scales),
            "d_unit": self.d_unit(c_array, active_scales),
            "D_m2_s": self.d_physical(c_array, active_scales),
            "d_hat": self.d_hat(c_array, active_scales),
            "t_unit": self.t_unit(c_array, active_scales),
            "t_plus": self.t_plus(c_array, active_scales),
        }


def validate_property_domain(
    transport: CubicBernsteinTransport,
    density: DensityLaw,
    *,
    scales: PhysicalScales | None = None,
    n_points: int = 501,
    denominator_margin_kg_m3: float = 5.0,
) -> dict[str, float]:
    """Screen transport and density functions over their full global domain.

    The 5 kg/m^3 default matches the physical denominator barrier used by the
    current PINN configuration. This check is deliberately stronger than the
    near-zero floating-point guard inside the ODE operator.
    """

    active_scales = PhysicalScales() if scales is None else scales
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    if (
        not np.isfinite(denominator_margin_kg_m3)
        or denominator_margin_kg_m3 <= 0.0
    ):
        raise ValueError(
            "denominator_margin_kg_m3 must be finite and positive."
        )

    c_min_nd = (
        transport.concentration_min_mol_m3
        / active_scales.concentration_mol_m3
    )
    c_max_nd = (
        transport.concentration_max_mol_m3
        / active_scales.concentration_mol_m3
    )
    c_grid = np.linspace(c_min_nd, c_max_nd, int(n_points), dtype=np.float64)

    d_hat = transport.d_hat(c_grid, active_scales)
    t_plus = transport.t_plus(c_grid, active_scales)
    rho = _float_array(
        density.rho_phys(c_grid, active_scales),
        "rho_phys",
    )
    rho_c = _float_array(
        density.drho_dc(c_grid, active_scales),
        "drho_dc",
    )
    try:
        rho = np.broadcast_to(rho, c_grid.shape).astype(np.float64, copy=True)
        rho_c = np.broadcast_to(rho_c, c_grid.shape).astype(
            np.float64,
            copy=True,
        )
    except ValueError as exc:
        raise ValueError(
            "Density functions must return scalars or arrays matching c_nd."
        ) from exc

    rho_minus_c_rho_c = rho - c_grid * rho_c
    rho_minus_m_c = (
        rho
        - active_scales.salt_molar_mass_kg_mol
        * active_scales.concentration_mol_m3
        * c_grid
    )
    margin = float(denominator_margin_kg_m3)
    if np.min(rho_minus_c_rho_c) <= margin:
        raise ValueError(
            "rho - c*drho/dc violates the full-domain physical margin: "
            f"minimum={np.min(rho_minus_c_rho_c):.6g} kg/m^3, "
            f"required>{margin:.6g}."
        )
    if np.min(rho_minus_m_c) <= margin:
        raise ValueError(
            "rho - M*C_ref*c violates the full-domain physical margin: "
            f"minimum={np.min(rho_minus_m_c):.6g} kg/m^3, "
            f"required>{margin:.6g}."
        )

    alpha = rho_minus_c_rho_c / rho_minus_m_c
    volume_factor = (
        active_scales.salt_molar_mass_kg_mol
        * active_scales.concentration_mol_m3
        - rho_c
    ) / rho_minus_c_rho_c
    identity_error = np.max(
        np.abs(alpha * (1.0 - c_grid * volume_factor) - 1.0)
    )
    if np.min(alpha) <= 0.0:
        raise ValueError("alpha must remain positive over the property domain.")
    if np.min(np.abs(volume_factor)) <= 1e-12:
        raise ValueError("V_hat is too close to zero over the property domain.")
    if identity_error > 5e-12:
        raise ValueError(
            "Density-derived alpha and V_hat failed their algebraic identity: "
            f"max error={identity_error:.6e}."
        )

    return {
        "D_hat_min": float(np.min(d_hat)),
        "D_hat_max": float(np.max(d_hat)),
        "t_plus_min": float(np.min(t_plus)),
        "t_plus_max": float(np.max(t_plus)),
        "rho_min_kg_m3": float(np.min(rho)),
        "rho_max_kg_m3": float(np.max(rho)),
        "rho_minus_c_rho_c_min_kg_m3": float(
            np.min(rho_minus_c_rho_c)
        ),
        "rho_minus_m_c_min_kg_m3": float(np.min(rho_minus_m_c)),
        "alpha_min": float(np.min(alpha)),
        "alpha_max": float(np.max(alpha)),
        "V_hat_min": float(np.min(volume_factor)),
        "V_hat_max": float(np.max(volume_factor)),
        "alpha_volume_identity_error": float(identity_error),
    }


@dataclass(frozen=True)
class PreparedBernsteinProblem:
    """A validated constant-current PDE problem ready for solve()."""

    transport: CubicBernsteinTransport
    density: DensityLaw
    scales: PhysicalScales
    model: NondimensionalElectrolyteMOL
    current_density_a_m2: float
    iota: float
    initial_concentration: FloatArray
    tau_eval: FloatArray
    property_validation: dict[str, float]

    @property
    def tau_span(self) -> tuple[float, float]:
        return float(self.tau_eval[0]), float(self.tau_eval[-1])

    def solve(
        self,
        *,
        method: Literal["BDF", "Radau"] = "BDF",
        rtol: float = 1e-7,
        atol: float = 1e-9,
        max_step: float = np.inf,
    ):
        """Run the prepared stiff time integration."""

        result = self.model.solve(
            self.tau_span,
            self.initial_concentration,
            tau_eval=self.tau_eval,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )
        if not result.success:
            raise RuntimeError(f"Forward solve failed: {result.message}")
        return result

    def preparation_summary(self) -> dict[str, float | int | str]:
        initial_diagnostics = self.model.diagnostics(
            self.tau_eval[0],
            self.initial_concentration,
        )
        properties = self.transport.evaluate(
            np.linspace(
                self.transport.concentration_min_mol_m3
                / self.scales.concentration_mol_m3,
                self.transport.concentration_max_mol_m3
                / self.scales.concentration_mol_m3,
                201,
            ),
            self.scales,
        )
        cell_widths = self.model.cell_widths
        neighbor_ratio = (
            float(
                np.max(
                    np.maximum(
                        cell_widths[1:] / cell_widths[:-1],
                        cell_widths[:-1] / cell_widths[1:],
                    )
                )
            )
            if cell_widths.size > 1
            else 1.0
        )
        return {
            "n_cells": self.model.n_cells,
            "mesh_type": (
                "uniform" if self.model.is_uniform else "static_nonuniform"
            ),
            "cell_width_min_dimensionless": float(np.min(cell_widths)),
            "cell_width_max_dimensionless": float(np.max(cell_widths)),
            "cell_width_min_um": float(
                np.min(cell_widths) * self.scales.length_m * 1e6
            ),
            "cell_width_max_um": float(
                np.max(cell_widths) * self.scales.length_m * 1e6
            ),
            "maximum_neighbor_width_ratio": neighbor_ratio,
            "n_output_times": int(self.tau_eval.size),
            "tau_start": float(self.tau_eval[0]),
            "tau_end": float(self.tau_eval[-1]),
            "time_end_hours": float(
                self.tau_eval[-1] * self.scales.time_s / 3600.0
            ),
            "current_density_a_m2": self.current_density_a_m2,
            "iota": self.iota,
            "D_min_m2_s": float(np.min(properties["D_m2_s"])),
            "D_max_m2_s": float(np.max(properties["D_m2_s"])),
            "t_plus_min": float(np.min(properties["t_plus"])),
            "t_plus_max": float(np.max(properties["t_plus"])),
            "initial_inventory": initial_diagnostics["inventory"],
            "initial_right_velocity": initial_diagnostics["right_velocity"],
            "initial_solvent_residual_linf": initial_diagnostics[
                "solvent_residual_linf"
            ],
            "rho_minus_c_rho_c_min_kg_m3": self.property_validation[
                "rho_minus_c_rho_c_min_kg_m3"
            ],
            "rho_minus_m_c_min_kg_m3": self.property_validation[
                "rho_minus_m_c_min_kg_m3"
            ],
            "alpha_volume_identity_error": self.property_validation[
                "alpha_volume_identity_error"
            ],
            "boundary_convention": "j_left=j_right=iota, v_left=0",
        }


@dataclass(frozen=True)
class PreparedCurrentCase:
    """One ordered member of a shared-property constant-current batch."""

    index: int
    current_density_a_m2: float
    iota: float
    problem: PreparedBernsteinProblem


@dataclass(frozen=True)
class PreparedCurrentBatch:
    """Prepared current cases that share one transport and density law."""

    transport: CubicBernsteinTransport
    density: DensityLaw
    scales: PhysicalScales
    cases: tuple[PreparedCurrentCase, ...]


def prepare_constant_current_problem(
    transport: CubicBernsteinTransport,
    density: DensityLaw,
    *,
    current_density_a_m2: float,
    scales: PhysicalScales | None = None,
    n_cells: int = 128,
    mesh_faces_nd: ArrayLike | None = None,
    tau_end: float = 0.1,
    n_output_times: int = 101,
    tau_eval: ArrayLike | None = None,
    initial_concentration: ArrayLike | float | None = None,
    advection: Literal["upwind", "centered"] = "upwind",
    denominator_margin_kg_m3: float = 5.0,
) -> PreparedBernsteinProblem:
    """Prepare and validate one constant-current forward problem.

    The project boundary convention is used:

        j(0,tau) = j(1,tau) = iota,
        v(0,tau) = 0.

    The reconstructed right velocity is retained as a compatibility
    diagnostic by electrolyte_mol.py.
    """

    active_scales = PhysicalScales() if scales is None else scales
    if not np.isfinite(current_density_a_m2):
        raise ValueError("current_density_a_m2 must be finite.")
    if mesh_faces_nd is None:
        active_n_cells = int(n_cells)
        active_faces = None
        if active_n_cells < 3:
            raise ValueError("n_cells must be at least 3.")
    else:
        active_faces = _float_array(mesh_faces_nd, "mesh_faces_nd")
        if active_faces.ndim != 1 or active_faces.size < 4:
            raise ValueError(
                "mesh_faces_nd must be one-dimensional with at least four faces."
            )
        active_n_cells = int(active_faces.size - 1)

    if tau_eval is None:
        if not np.isfinite(tau_end) or tau_end <= 0.0:
            raise ValueError("tau_end must be finite and positive.")
        if n_output_times < 2:
            raise ValueError("n_output_times must be at least 2.")
        output_times = np.linspace(
            0.0,
            float(tau_end),
            int(n_output_times),
            dtype=np.float64,
        )
    else:
        output_times = _float_array(tau_eval, "tau_eval")
        if output_times.ndim != 1 or output_times.size < 2:
            raise ValueError(
                "tau_eval must be one-dimensional with at least two values."
            )
        if output_times[0] < 0.0 or np.any(np.diff(output_times) <= 0.0):
            raise ValueError(
                "tau_eval must start at or above zero and be strictly increasing."
            )

    config = MOLConfig(
        n_cells=active_n_cells,
        advection=advection,
        face_coordinates=active_faces,
    )
    iota = active_scales.current_to_dimensionless(current_density_a_m2)
    properties = transport.as_electrolyte_properties(density, active_scales)
    property_validation = validate_property_domain(
        transport,
        density,
        scales=active_scales,
        denominator_margin_kg_m3=denominator_margin_kg_m3,
    )
    model = NondimensionalElectrolyteMOL(
        properties=properties,
        current=constant_current(iota),
        scales=active_scales,
        config=config,
    )

    if initial_concentration is None:
        c0 = np.ones(model.n_cells, dtype=np.float64)
    else:
        initial_array = _float_array(
            initial_concentration,
            "initial_concentration",
        )
        if initial_array.ndim == 0:
            c0 = np.full(
                model.n_cells,
                float(initial_array),
                dtype=np.float64,
            )
        else:
            c0 = initial_array.copy()
        if c0.shape != (model.n_cells,):
            raise ValueError(
                f"initial_concentration must be scalar or shape "
                f"({model.n_cells},), got {c0.shape}."
            )

    # Validate the complete property and flux path before returning the problem.
    model.evaluate_properties(c0)
    initial_flux = model.evaluate_fluxes(float(output_times[0]), c0)
    initial_rhs = model.rhs(float(output_times[0]), c0)
    if not (
        np.all(np.isfinite(initial_flux.total_flux_faces))
        and np.all(np.isfinite(initial_flux.velocity_faces))
        and np.all(np.isfinite(initial_rhs))
    ):
        raise ValueError("Prepared problem produced non-finite initial fields.")

    return PreparedBernsteinProblem(
        transport=transport,
        density=density,
        scales=active_scales,
        model=model,
        current_density_a_m2=float(current_density_a_m2),
        iota=float(iota),
        initial_concentration=c0,
        tau_eval=output_times,
        property_validation=property_validation,
    )


def prepare_constant_current_cases(
    transport: CubicBernsteinTransport,
    density: DensityLaw,
    current_densities_a_m2: ArrayLike,
    *,
    scales: PhysicalScales | None = None,
    n_cells: int = 128,
    mesh_faces_nd: ArrayLike | None = None,
    tau_end: float = 0.1,
    n_output_times: int = 101,
    tau_eval: ArrayLike | None = None,
    initial_concentration: ArrayLike | float | None = None,
    advection: Literal["upwind", "centered"] = "upwind",
    denominator_margin_kg_m3: float = 5.0,
) -> PreparedCurrentBatch:
    """Prepare an ordered current batch with identical material definitions.

    This function performs only construction and preflight evaluation. It does
    not call :meth:`PreparedBernsteinProblem.solve`. Current order and sign are
    preserved, and repeated values are allowed at this generic layer so callers
    can deliberately construct controls or replicates.
    """

    currents = _float_array(
        current_densities_a_m2,
        "current_densities_a_m2",
    )
    if currents.ndim != 1 or currents.size == 0:
        raise ValueError(
            "current_densities_a_m2 must be a nonempty one-dimensional array."
        )

    active_scales = PhysicalScales() if scales is None else scales
    cases: list[PreparedCurrentCase] = []
    for index, current_density in enumerate(currents):
        problem = prepare_constant_current_problem(
            transport,
            density,
            current_density_a_m2=float(current_density),
            scales=active_scales,
            n_cells=n_cells,
            mesh_faces_nd=mesh_faces_nd,
            tau_end=tau_end,
            n_output_times=n_output_times,
            tau_eval=tau_eval,
            initial_concentration=initial_concentration,
            advection=advection,
            denominator_margin_kg_m3=denominator_margin_kg_m3,
        )
        cases.append(
            PreparedCurrentCase(
                index=index,
                current_density_a_m2=float(current_density),
                iota=problem.iota,
                problem=problem,
            )
        )

    return PreparedCurrentBatch(
        transport=transport,
        density=density,
        scales=active_scales,
        cases=tuple(cases),
    )


def _demo() -> None:
    """Prepare and solve a short demonstration without reading any data."""

    transport = CubicBernsteinTransport(
        d_coefficients_01=(0.30, 0.65, 0.65, 0.30),
        t_coefficients_01=(0.45, 0.50, 0.55, 0.60),
    )

    # Placeholder known density for forward-model construction. Replace this
    # with the experimentally known density or CubicBernsteinDensityLaw.
    density = ConstantDensityLaw(rho_kg_m3=2000.0)

    problem = prepare_constant_current_problem(
        transport,
        density,
        current_density_a_m2=2.9,
        n_cells=80,
        tau_end=0.05,
        n_output_times=26,
    )
    print("Prepared problem")
    print(problem.preparation_summary())

    solution = problem.solve(max_step=0.002)
    final_diagnostics = problem.model.diagnostics(
        solution.t[-1],
        solution.y[:, -1],
    )
    print("Solve successful")
    print(final_diagnostics)


__all__ = [
    "ConstantDensityLaw",
    "CubicBernsteinDensityLaw",
    "CubicBernsteinTransport",
    "DensityLaw",
    "PreparedBernsteinProblem",
    "PreparedCurrentBatch",
    "PreparedCurrentCase",
    "ScaledDerivativeDensityLaw",
    "bernstein_basis",
    "bernstein_curve",
    "bernstein_curve_derivative",
    "prepare_constant_current_problem",
    "prepare_constant_current_cases",
    "validate_property_domain",
]


if __name__ == "__main__":
    _demo()

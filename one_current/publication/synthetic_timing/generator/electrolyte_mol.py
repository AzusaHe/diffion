"""Conservative method-of-lines model for the 1D electrolyte equations.

The module contains no dataset or COMSOL dependencies.  It implements the
nondimensional equations used by the PINN code in this project,

    c_tau + J_x = 0,
    J = q + c v,
    q = -d(c) alpha(c) c_x + t_plus(c) iota(tau),
    q_x + v_x / V(c) = 0.

Cell-average concentration is the differential state.  The non-convective
flux q and solvent velocity v are eliminated algebraically at every RHS
evaluation, leaving a stiff ODE suitable for scipy.integrate.solve_ivp with
method="BDF" or method="Radau".

Boundary-condition note
-----------------------
The solvent equation is first order in space.  The reduced ODE therefore uses
two prescribed *total* salt fluxes and one velocity reference (v_left).  The
right velocity is an output and should be checked.  Prescribing both total
fluxes and both velocity endpoints adds a global compatibility constraint and
turns the model into a constrained DAE; see NONDIMENSIONAL_ODE_SYSTEM.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]
ScalarFunction = Callable[[float], float]
ArrayFunction = Callable[[FloatArray], ArrayLike]


@dataclass(frozen=True)
class PhysicalScales:
    """Reference quantities used by the project's nondimensionalization."""

    length_m: float = 580e-6
    diffusivity_m2_s: float = 1e-11
    concentration_mol_m3: float = 3000.0
    density_kg_m3: float = 1000.0
    salt_molar_mass_kg_mol: float = 0.28709
    faraday_c_mol: float = 96485.0
    cation_charge: float = 1.0
    cation_stoichiometry: float = 1.0

    def __post_init__(self) -> None:
        positive = {
            "length_m": self.length_m,
            "diffusivity_m2_s": self.diffusivity_m2_s,
            "concentration_mol_m3": self.concentration_mol_m3,
            "density_kg_m3": self.density_kg_m3,
            "salt_molar_mass_kg_mol": self.salt_molar_mass_kg_mol,
            "faraday_c_mol": self.faraday_c_mol,
            "cation_charge": self.cation_charge,
            "cation_stoichiometry": self.cation_stoichiometry,
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive; got {value!r}.")

    @property
    def time_s(self) -> float:
        """Diffusion time L^2 / D_ref."""

        return self.length_m**2 / self.diffusivity_m2_s

    @property
    def velocity_m_s(self) -> float:
        """Velocity scale D_ref / L."""

        return self.diffusivity_m2_s / self.length_m

    @property
    def molar_flux_mol_m2_s(self) -> float:
        """Salt-flux scale D_ref C_ref / L."""

        return self.diffusivity_m2_s * self.concentration_mol_m3 / self.length_m

    @property
    def current_density_a_m2(self) -> float:
        """Current-density scale z nu F D_ref C_ref / L."""

        return (
            self.cation_charge
            * self.cation_stoichiometry
            * self.faraday_c_mol
            * self.molar_flux_mol_m2_s
        )

    def current_to_dimensionless(self, current_a_m2: float) -> float:
        return float(current_a_m2) / self.current_density_a_m2

    def current_to_dimensional(self, iota: float) -> float:
        return float(iota) * self.current_density_a_m2

    def time_to_dimensionless(self, time_s: ArrayLike) -> FloatArray:
        return np.asarray(time_s, dtype=np.float64) / self.time_s

    def time_to_dimensional(self, tau: ArrayLike) -> FloatArray:
        return np.asarray(tau, dtype=np.float64) * self.time_s


@dataclass(frozen=True)
class ElectrolyteProperties:
    """Concentration-dependent material functions.

    All callables receive nondimensional concentration ``c = C / C_ref``.

    ``d_hat``
        D(C) / D_ref.
    ``t_plus``
        Solvent-reference cation transference number.
    ``rho_phys``
        Physical solution density rho(C), kg m^-3.
    ``drho_dc``
        Derivative with respect to *dimensionless* c, kg m^-3.  Thus
        drho_dc = C_ref * d rho / d C.
    """

    d_hat: ArrayFunction
    t_plus: ArrayFunction
    rho_phys: ArrayFunction
    drho_dc: ArrayFunction

    @staticmethod
    def constant(
        d_hat: float = 1.0,
        t_plus: float = 0.4,
        rho_kg_m3: float = 2000.0,
        drho_dc_kg_m3: float = 0.0,
    ) -> "ElectrolyteProperties":
        """Create a constant-property model, useful for checks and examples."""

        def constant_like(value: float) -> ArrayFunction:
            return lambda c: np.full_like(np.asarray(c, dtype=np.float64), value)

        return ElectrolyteProperties(
            d_hat=constant_like(float(d_hat)),
            t_plus=constant_like(float(t_plus)),
            rho_phys=constant_like(float(rho_kg_m3)),
            drho_dc=constant_like(float(drho_dc_kg_m3)),
        )


@dataclass(frozen=True)
class MOLConfig:
    """Spatial discretization and physical guardrails."""

    n_cells: int = 100
    advection: Literal["upwind", "centered"] = "upwind"
    face_coordinates: ArrayLike | None = None
    concentration_floor: float = 1e-8
    denominator_floor: float = 1e-10
    property_floor: float = 1e-12

    def __post_init__(self) -> None:
        if self.n_cells < 3:
            raise ValueError("n_cells must be at least 3.")
        if self.advection not in {"upwind", "centered"}:
            raise ValueError("advection must be 'upwind' or 'centered'.")
        if self.face_coordinates is not None:
            faces = np.asarray(self.face_coordinates, dtype=np.float64)
            if faces.ndim != 1 or faces.size != self.n_cells + 1:
                raise ValueError(
                    "face_coordinates must be one-dimensional with "
                    "n_cells + 1 entries."
                )
            if not np.all(np.isfinite(faces)):
                raise ValueError("face_coordinates contains non-finite values.")
            if not np.isclose(faces[0], 0.0, rtol=0.0, atol=1e-14):
                raise ValueError("face_coordinates must start at zero.")
            if not np.isclose(faces[-1], 1.0, rtol=0.0, atol=1e-14):
                raise ValueError("face_coordinates must end at one.")
            if np.any(np.diff(faces) <= 0.0):
                raise ValueError("face_coordinates must be strictly increasing.")
            faces = faces.copy()
            faces[0] = 0.0
            faces[-1] = 1.0
            object.__setattr__(
                self,
                "face_coordinates",
                tuple(float(value) for value in faces),
            )
        for name in ("concentration_floor", "denominator_floor", "property_floor"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")


@dataclass(frozen=True)
class FluxState:
    """Algebraic fields associated with one concentration state."""

    q_faces: FloatArray
    velocity_faces: FloatArray
    total_flux_faces: FloatArray
    advected_concentration_faces: FloatArray
    d_hat_cells: FloatArray
    t_plus_cells: FloatArray
    alpha_cells: FloatArray
    volume_factor_cells: FloatArray
    solvent_balance_residual_cells: FloatArray
    iota: float
    left_total_flux: float
    right_total_flux: float

    @property
    def right_velocity(self) -> float:
        return float(self.velocity_faces[-1])


class NondimensionalElectrolyteMOL:
    """Cell-centered finite-volume reduction to a stiff ODE.

    Parameters
    ----------
    properties:
        Material-property functions of nondimensional concentration.
    current:
        Signed dimensionless current ``iota(tau)``.
    left_total_flux, right_total_flux:
        Directed (+x) dimensionless total salt fluxes.  If omitted, each is
        set equal to ``current(tau)``, matching the current project code.
    v_left:
        The single velocity reference required by the first-order solvent
        equation.  The project convention uses zero.
    """

    def __init__(
        self,
        properties: ElectrolyteProperties,
        current: ScalarFunction,
        *,
        scales: PhysicalScales | None = None,
        config: MOLConfig | None = None,
        left_total_flux: ScalarFunction | None = None,
        right_total_flux: ScalarFunction | None = None,
        v_left: ScalarFunction | None = None,
    ) -> None:
        self.properties = properties
        self.current = current
        self.scales = PhysicalScales() if scales is None else scales
        self.config = MOLConfig() if config is None else config
        self.left_total_flux = current if left_total_flux is None else left_total_flux
        self.right_total_flux = current if right_total_flux is None else right_total_flux
        self.v_left = (lambda _tau: 0.0) if v_left is None else v_left

        self.n_cells = self.config.n_cells
        if self.config.face_coordinates is None:
            self.x_faces = np.linspace(
                0.0,
                1.0,
                self.n_cells + 1,
                dtype=np.float64,
            )
        else:
            self.x_faces = np.asarray(
                self.config.face_coordinates,
                dtype=np.float64,
            )
        self.cell_widths = np.diff(self.x_faces)
        self.x_cells = 0.5 * (self.x_faces[:-1] + self.x_faces[1:])
        nominal_dx = 1.0 / self.n_cells
        self.is_uniform = bool(
            np.allclose(
                self.cell_widths,
                nominal_dx,
                rtol=0.0,
                atol=2e-15,
            )
        )
        # Preserve the legacy scalar only when it is mathematically valid.
        # Nonuniform callers must use cell_widths explicitly.
        self.dx = nominal_dx if self.is_uniform else float("nan")
        self.left_center_to_face = self.x_faces[1:-1] - self.x_cells[:-1]
        self.right_face_to_center = self.x_cells[1:] - self.x_faces[1:-1]
        center_distance = self.left_center_to_face + self.right_face_to_center
        self.face_weight_left = self.right_face_to_center / center_distance
        self.face_weight_right = self.left_center_to_face / center_distance

    @staticmethod
    def _as_cell_array(values: ArrayLike, reference: FloatArray, name: str) -> FloatArray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 0:
            arr = np.full_like(reference, float(arr))
        try:
            arr = np.broadcast_to(arr, reference.shape).astype(np.float64, copy=True)
        except ValueError as exc:
            raise ValueError(
                f"Property {name} returned shape {arr.shape}; expected a scalar or {reference.shape}."
            ) from exc
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Property {name} returned non-finite values.")
        return arr

    def evaluate_properties(
        self, c: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return d_hat, t_plus, alpha, and V_hat at cell centers."""

        c_arr = np.asarray(c, dtype=np.float64)
        if c_arr.shape != (self.n_cells,):
            raise ValueError(f"c must have shape ({self.n_cells},), got {c_arr.shape}.")
        if not np.all(np.isfinite(c_arr)):
            raise ValueError("c contains non-finite values.")
        if np.min(c_arr) <= self.config.concentration_floor:
            raise ValueError(
                "c reached or crossed the configured concentration floor: "
                f"min(c)={np.min(c_arr):.6e}."
            )

        d_hat = self._as_cell_array(self.properties.d_hat(c_arr), c_arr, "d_hat")
        t_plus = self._as_cell_array(self.properties.t_plus(c_arr), c_arr, "t_plus")
        rho = self._as_cell_array(self.properties.rho_phys(c_arr), c_arr, "rho_phys")
        rho_c = self._as_cell_array(self.properties.drho_dc(c_arr), c_arr, "drho_dc")

        if np.min(d_hat) <= self.config.property_floor:
            raise ValueError(f"d_hat must remain positive; min={np.min(d_hat):.6e}.")

        c_ref = self.scales.concentration_mol_m3
        molar_mass = self.scales.salt_molar_mass_kg_mol
        rho_minus_c_rho_c = rho - c_arr * rho_c
        rho_minus_m_c = rho - molar_mass * c_ref * c_arr

        floor = self.config.denominator_floor
        if np.min(np.abs(rho_minus_c_rho_c)) <= floor:
            raise ValueError("rho - c*drho/dc is too close to zero.")
        if np.min(np.abs(rho_minus_m_c)) <= floor:
            raise ValueError("rho - M*C_ref*c is too close to zero.")

        alpha = rho_minus_c_rho_c / rho_minus_m_c
        volume_factor = (molar_mass * c_ref - rho_c) / rho_minus_c_rho_c

        if np.min(alpha) <= self.config.property_floor:
            raise ValueError(f"alpha must remain positive; min={np.min(alpha):.6e}.")
        if np.min(np.abs(volume_factor)) <= self.config.property_floor:
            raise ValueError("V_hat is too close to zero.")

        return d_hat, t_plus, alpha, volume_factor

    @staticmethod
    def _harmonic_mean(left: FloatArray, right: FloatArray) -> FloatArray:
        return 2.0 * left * right / (left + right)

    def evaluate_fluxes(self, tau: float, c: ArrayLike) -> FluxState:
        """Eliminate q and v algebraically for one concentration state."""

        c_arr = np.asarray(c, dtype=np.float64)
        d_hat, t_plus, alpha, volume_factor = self.evaluate_properties(c_arr)
        transport = d_hat * alpha

        n = self.n_cells
        iota = float(self.current(float(tau)))
        j_left = float(self.left_total_flux(float(tau)))
        j_right = float(self.right_total_flux(float(tau)))
        v_left = float(self.v_left(float(tau)))
        for name, value in {
            "iota": iota,
            "left total flux": j_left,
            "right total flux": j_right,
            "left velocity": v_left,
        }.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} is not finite at tau={tau!r}.")

        q = np.empty(n + 1, dtype=np.float64)
        velocity = np.empty(n + 1, dtype=np.float64)

        # At the left boundary J = q + c*v supplies q once v_left and J_left
        # are prescribed.  The adjacent cell value is the boundary trace.
        q[0] = j_left - c_arr[0] * v_left
        velocity[0] = v_left

        # Conservative diffusive-migrative fluxes at interior faces.
        conductance = 1.0 / (
            self.left_center_to_face / transport[:-1]
            + self.right_face_to_center / transport[1:]
        )
        t_face = (
            self.face_weight_left * t_plus[:-1]
            + self.face_weight_right * t_plus[1:]
        )
        q[1:n] = -conductance * (c_arr[1:] - c_arr[:-1]) + iota * t_face

        # Integrate the algebraic solvent balance through all but the final
        # cell.  This is an O(N) cumulative sum, not a differentiable neural
        # quadrature.  The final q is still unknown because J_right is the BC.
        increments = -volume_factor[:-1] * (q[1:n] - q[: n - 1])
        velocity[1:n] = v_left + np.cumsum(increments)

        # Final cell: solve the scalar linear system consisting of
        #   v_N = v_{N-1} - V_R (q_N - q_{N-1})
        #   J_R = q_N + c_R v_N.
        c_right = c_arr[-1]
        v_previous = velocity[n - 1]
        q_previous = q[n - 1]
        v_factor = volume_factor[-1]
        denominator = 1.0 - c_right * v_factor
        if abs(denominator) <= self.config.denominator_floor:
            raise ValueError(
                "The right-boundary algebraic solve is singular because "
                f"1 - c*V_hat = {denominator:.6e}."
            )
        q[n] = (
            j_right
            - c_right * v_previous
            - c_right * v_factor * q_previous
        ) / denominator
        velocity[n] = v_previous - v_factor * (q[n] - q_previous)

        c_face = np.empty(n + 1, dtype=np.float64)
        c_face[0] = c_arr[0]
        c_face[n] = c_arr[-1]
        if self.config.advection == "centered":
            c_face[1:n] = (
                self.face_weight_left * c_arr[:-1]
                + self.face_weight_right * c_arr[1:]
            )
        else:
            c_face[1:n] = np.where(velocity[1:n] >= 0.0, c_arr[:-1], c_arr[1:])

        total_flux = q + c_face * velocity
        # These assignments remove only roundoff from the two algebraic BCs.
        total_flux[0] = j_left
        total_flux[n] = j_right

        solvent_residual = (q[1:] - q[:-1]) + (
            velocity[1:] - velocity[:-1]
        ) / volume_factor

        return FluxState(
            q_faces=q,
            velocity_faces=velocity,
            total_flux_faces=total_flux,
            advected_concentration_faces=c_face,
            d_hat_cells=d_hat,
            t_plus_cells=t_plus,
            alpha_cells=alpha,
            volume_factor_cells=volume_factor,
            solvent_balance_residual_cells=solvent_residual,
            iota=iota,
            left_total_flux=j_left,
            right_total_flux=j_right,
        )

    def rhs(self, tau: float, c: ArrayLike) -> FloatArray:
        """Return dc/dtau for scipy's ODE interface."""

        flux = self.evaluate_fluxes(tau, c)
        return -(
            flux.total_flux_faces[1:] - flux.total_flux_faces[:-1]
        ) / self.cell_widths

    def inventory(self, c: ArrayLike) -> float:
        """Dimensionless integral of concentration over x in [0, 1]."""

        c_arr = np.asarray(c, dtype=np.float64)
        if c_arr.shape != (self.n_cells,):
            raise ValueError(f"c must have shape ({self.n_cells},), got {c_arr.shape}.")
        return float(np.sum(self.cell_widths * c_arr))

    def inventory_rate(self, tau: float, c: ArrayLike) -> float:
        """Return d/dtau integral(c dx), computed from the ODE RHS."""

        return float(np.sum(self.cell_widths * self.rhs(tau, c)))

    def diagnostics(self, tau: float, c: ArrayLike) -> dict[str, float]:
        """Return conservation, algebraic, and boundary diagnostics."""

        flux = self.evaluate_fluxes(tau, c)
        rhs = -(
            flux.total_flux_faces[1:] - flux.total_flux_faces[:-1]
        ) / self.cell_widths
        return {
            "inventory": self.inventory(c),
            "inventory_rate": float(np.sum(self.cell_widths * rhs)),
            "boundary_inventory_rate": float(
                flux.left_total_flux - flux.right_total_flux
            ),
            "right_velocity": flux.right_velocity,
            "solvent_residual_linf": float(
                np.max(np.abs(flux.solvent_balance_residual_cells))
            ),
            "rhs_l2": float(np.sqrt(np.sum(self.cell_widths * rhs**2))),
            "min_concentration": float(np.min(np.asarray(c, dtype=np.float64))),
            "max_concentration": float(np.max(np.asarray(c, dtype=np.float64))),
        }

    def solve(
        self,
        tau_span: tuple[float, float],
        c0: ArrayLike | None = None,
        *,
        tau_eval: ArrayLike | None = None,
        method: Literal["BDF", "Radau"] = "BDF",
        rtol: float = 1e-7,
        atol: float = 1e-9,
        max_step: float = np.inf,
    ):
        """Integrate the reduced stiff ODE with SciPy.

        SciPy is imported lazily so the nondimensionalization and RHS can be
        used in lightweight environments that only have NumPy installed.
        """

        try:
            from scipy.integrate import solve_ivp
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "SciPy is required only for solve(). Install scipy or run this "
                "module in an environment that provides scipy.integrate.solve_ivp."
            ) from exc

        tau_start, tau_end = map(float, tau_span)
        if not (np.isfinite(tau_start) and np.isfinite(tau_end) and tau_end > tau_start):
            raise ValueError("tau_span must contain finite values with end > start.")
        if method not in {"BDF", "Radau"}:
            raise ValueError("method must be 'BDF' or 'Radau'.")
        if c0 is None:
            initial = np.ones(self.n_cells, dtype=np.float64)
        else:
            initial = np.asarray(c0, dtype=np.float64)
        self.evaluate_properties(initial)

        if tau_eval is None:
            evaluation_times = None
        else:
            evaluation_times = np.asarray(tau_eval, dtype=np.float64)
            if evaluation_times.ndim != 1:
                raise ValueError("tau_eval must be one-dimensional.")
            if np.any(np.diff(evaluation_times) <= 0.0):
                raise ValueError("tau_eval must be strictly increasing.")
            if evaluation_times[0] < tau_start or evaluation_times[-1] > tau_end:
                raise ValueError("tau_eval must lie inside tau_span.")

        return solve_ivp(
            self.rhs,
            (tau_start, tau_end),
            initial,
            method=method,
            t_eval=evaluation_times,
            rtol=float(rtol),
            atol=float(atol),
            max_step=float(max_step),
        )

    def dimensional_fields(
        self, tau: float, c: ArrayLike
    ) -> dict[str, FloatArray | float]:
        """Evaluate a state and convert coordinates/fields to physical units."""

        c_arr = np.asarray(c, dtype=np.float64)
        flux = self.evaluate_fluxes(tau, c_arr)
        return {
            "x_cells_m": self.x_cells * self.scales.length_m,
            "x_faces_m": self.x_faces * self.scales.length_m,
            "time_s": float(tau) * self.scales.time_s,
            "concentration_mol_m3": c_arr * self.scales.concentration_mol_m3,
            "velocity_m_s": flux.velocity_faces * self.scales.velocity_m_s,
            "q_mol_m2_s": flux.q_faces * self.scales.molar_flux_mol_m2_s,
            "total_flux_mol_m2_s": (
                flux.total_flux_faces * self.scales.molar_flux_mol_m2_s
            ),
        }


def constant_current(iota: float) -> ScalarFunction:
    """Return a dimensionless constant-current protocol."""

    value = float(iota)
    if not np.isfinite(value):
        raise ValueError("iota must be finite.")
    return lambda _tau: value


__all__ = [
    "ElectrolyteProperties",
    "FluxState",
    "MOLConfig",
    "NondimensionalElectrolyteMOL",
    "PhysicalScales",
    "constant_current",
]

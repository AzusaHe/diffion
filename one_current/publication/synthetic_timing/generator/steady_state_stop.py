"""Fixed-checkpoint steady-state monitor and early-stop integration driver.

The stopping decision never uses an adaptive solver step. Concentration and
flux metrics are evaluated only at a fixed physical interval (240 s by
default), and both must pass for three consecutive checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nondimensional_bernstein_pde import PreparedBernsteinProblem


FloatArray = NDArray[np.float64]
StopStatus = Literal[
    "steady",
    "concentration_limited",
    "invalid",
    "solver_failed",
    "max_time",
]
SolverMethod = Literal["BDF", "Radau"]


class _InvalidModelState(RuntimeError):
    """A numerically representable state that violates the physical model."""


class _TrialConcentrationFloor(RuntimeError):
    """An implicit trial state crossed the hard numerical positivity floor."""

    def __init__(self, minimum: float) -> None:
        self.minimum = float(minimum)
        super().__init__(
            "implicit trial concentration crossed the numerical floor: "
            f"min(c)={self.minimum:.6e}"
        )


class _TrialConcentrationDomain(RuntimeError):
    """An implicit trial state left the Bernstein concentration domain."""

    def __init__(
        self,
        minimum: float,
        maximum: float,
        domain_minimum: float,
        domain_maximum: float,
    ) -> None:
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.domain_minimum = float(domain_minimum)
        self.domain_maximum = float(domain_maximum)
        super().__init__(
            "implicit trial concentration left the Bernstein domain: "
            f"range=[{self.minimum:.6e}, {self.maximum:.6e}], allowed "
            f"[{self.domain_minimum:.6e}, {self.domain_maximum:.6e}]"
        )


@dataclass(frozen=True)
class _StateDiagnostics:
    concentration: FloatArray
    minimum: float
    maximum: float
    total_flux_faces: FloatArray
    iota: float
    rhs: FloatArray


@dataclass(frozen=True)
class SteadyStateConfig:
    """Numerical definition of steady state at fixed checkpoints.

    ``concentration_noise_nd`` and ``flux_scale_floor`` are explicit synthetic
    data defaults, not experimentally calibrated noise levels. Production runs
    should replace them with measured or deliberately selected scales.
    ``concentration_scale_floor_nd`` is only a normalization floor and is
    independent of the model's physical positivity floor.
    """

    check_interval_s: float = 240.0
    concentration_relative_tolerance: float = 1e-3
    flux_relative_tolerance: float = 1e-3
    consecutive_checks_required: int = 3
    concentration_noise_nd: float = 0.0
    concentration_scale_floor_nd: float = 1e-8
    flux_scale_floor: float = 1e-8
    require_rhs_residual: bool = False
    rhs_relative_tolerance: float = 1e-3
    concentration_domain_tolerance_nd: float = 1e-12
    concentration_stop_nd: float = 1e-4
    event_time_tolerance_s: float = 1e-6
    event_scan_substeps: int = 8
    maximum_step_restarts: int = 12

    def __post_init__(self) -> None:
        positive = {
            "check_interval_s": self.check_interval_s,
            "concentration_relative_tolerance": (
                self.concentration_relative_tolerance
            ),
            "flux_relative_tolerance": self.flux_relative_tolerance,
            "concentration_scale_floor_nd": self.concentration_scale_floor_nd,
            "flux_scale_floor": self.flux_scale_floor,
            "rhs_relative_tolerance": self.rhs_relative_tolerance,
            "concentration_stop_nd": self.concentration_stop_nd,
            "event_time_tolerance_s": self.event_time_tolerance_s,
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        nonnegative = {
            "concentration_noise_nd": self.concentration_noise_nd,
            "concentration_domain_tolerance_nd": (
                self.concentration_domain_tolerance_nd
            ),
        }
        for name, value in nonnegative.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if (
            isinstance(self.consecutive_checks_required, bool)
            or not isinstance(self.consecutive_checks_required, int)
            or self.consecutive_checks_required < 1
        ):
            raise ValueError("consecutive_checks_required must be a positive integer.")
        if not isinstance(self.require_rhs_residual, bool):
            raise ValueError("require_rhs_residual must be Boolean.")
        for name, value in {
            "event_scan_substeps": self.event_scan_substeps,
            "maximum_step_restarts": self.maximum_step_restarts,
        }.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True)
class SteadyStateCheck:
    """One fixed-interval stopping evaluation."""

    check_index: int
    tau: float
    time_s: float
    valid: bool
    failure_reason: str | None
    concentration_change_linf: float
    concentration_normalization_scale: float
    relative_concentration_change: float
    flux_deviation_from_iota_linf: float
    flux_normalization_scale: float
    relative_flux_nonuniformity: float
    rhs_linf: float
    relative_rhs_residual: float
    passed: bool
    consecutive_passes: int
    min_concentration_nd: float
    max_concentration_nd: float
    inventory_drift_abs: float
    inventory_drift_relative: float

    def to_dict(self) -> dict[str, object]:
        return {
            "check_index": self.check_index,
            "tau": self.tau,
            "time_s": self.time_s,
            "valid": self.valid,
            "failure_reason": self.failure_reason,
            "concentration_change_linf": self.concentration_change_linf,
            "concentration_normalization_scale": (
                self.concentration_normalization_scale
            ),
            "relative_concentration_change": (
                self.relative_concentration_change
            ),
            "flux_deviation_from_iota_linf": (
                self.flux_deviation_from_iota_linf
            ),
            "flux_normalization_scale": self.flux_normalization_scale,
            "relative_flux_nonuniformity": (
                self.relative_flux_nonuniformity
            ),
            "rhs_linf": self.rhs_linf,
            "relative_rhs_residual": self.relative_rhs_residual,
            "passed": self.passed,
            "consecutive_passes": self.consecutive_passes,
            "min_concentration_nd": self.min_concentration_nd,
            "max_concentration_nd": self.max_concentration_nd,
            "inventory_drift_abs": self.inventory_drift_abs,
            "inventory_drift_relative": self.inventory_drift_relative,
        }


@dataclass(frozen=True)
class SteadyStateSolveResult:
    """Checkpoint states and termination metadata from an early-stop solve."""

    status: StopStatus
    message: str
    tau: FloatArray
    time_s: FloatArray
    concentration_nd: FloatArray
    checks: tuple[SteadyStateCheck, ...]
    method: SolverMethod
    config: SteadyStateConfig
    termination_time_s: float
    nfev: int
    njev: int
    nlu: int
    n_steps: int
    n_step_restarts: int
    termination_concentration_nd: FloatArray
    concentration_limit_reached: bool
    limit_event_time_s: float
    limit_event_tau: float
    limit_event_cell_index: int
    limit_event_x_nd: float
    limit_event_min_concentration_nd: float

    @property
    def steady_state_reached(self) -> bool:
        return self.status == "steady"

    @property
    def numerical_integration_succeeded(self) -> bool:
        return self.status in {
            "steady",
            "max_time",
            "concentration_limited",
        }

    @property
    def physically_resolved(self) -> bool:
        return self.status in {"steady", "concentration_limited"}

    @property
    def stop_time_s(self) -> float:
        return self.termination_time_s

    @property
    def last_valid_time_s(self) -> float:
        return float(self.time_s[-1]) if self.time_s.size else float("nan")

    def summary(self) -> dict[str, object]:
        final_check = self.checks[-1] if self.checks else None
        return {
            "status": self.status,
            "message": self.message,
            "steady_state_reached": self.steady_state_reached,
            "numerical_integration_succeeded": (
                self.numerical_integration_succeeded
            ),
            "physically_resolved": self.physically_resolved,
            "stop_time_s": self.stop_time_s,
            "last_valid_time_s": self.last_valid_time_s,
            "n_stored_states": int(self.tau.size),
            "n_fixed_checks": len(self.checks),
            "final_consecutive_passes": (
                final_check.consecutive_passes if final_check is not None else 0
            ),
            "method": self.method,
            "steady_state_config": {
                "check_interval_s": self.config.check_interval_s,
                "concentration_relative_tolerance": (
                    self.config.concentration_relative_tolerance
                ),
                "flux_relative_tolerance": self.config.flux_relative_tolerance,
                "consecutive_checks_required": (
                    self.config.consecutive_checks_required
                ),
                "concentration_noise_nd": self.config.concentration_noise_nd,
                "concentration_scale_floor_nd": (
                    self.config.concentration_scale_floor_nd
                ),
                "flux_scale_floor": self.config.flux_scale_floor,
                "require_rhs_residual": self.config.require_rhs_residual,
                "rhs_relative_tolerance": (
                    self.config.rhs_relative_tolerance
                ),
                "concentration_stop_nd": (
                    self.config.concentration_stop_nd
                ),
                "event_time_tolerance_s": (
                    self.config.event_time_tolerance_s
                ),
                "event_scan_substeps": self.config.event_scan_substeps,
                "maximum_step_restarts": (
                    self.config.maximum_step_restarts
                ),
            },
            "nfev": self.nfev,
            "njev": self.njev,
            "nlu": self.nlu,
            "n_steps": self.n_steps,
            "n_step_restarts": self.n_step_restarts,
            "concentration_limit_reached": self.concentration_limit_reached,
            "limit_event_time_s": self.limit_event_time_s,
            "limit_event_cell_index": self.limit_event_cell_index,
            "limit_event_x_nd": self.limit_event_x_nd,
            "limit_event_min_concentration_nd": (
                self.limit_event_min_concentration_nd
            ),
        }


class SteadyStateMonitor:
    """Stateful stopping monitor evaluated only at fixed checkpoint times."""

    def __init__(
        self,
        problem: PreparedBernsteinProblem,
        config: SteadyStateConfig | None = None,
        *,
        initial_tau: float | None = None,
        initial_concentration: ArrayLike | None = None,
    ) -> None:
        self.problem = problem
        self.config = SteadyStateConfig() if config is None else config
        self.initial_tau = (
            float(problem.tau_eval[0])
            if initial_tau is None
            else float(initial_tau)
        )
        self.domain_min_nd = (
            problem.transport.concentration_min_mol_m3
            / problem.scales.concentration_mol_m3
        )
        self.domain_max_nd = (
            problem.transport.concentration_max_mol_m3
            / problem.scales.concentration_mol_m3
        )
        initial = (
            problem.initial_concentration
            if initial_concentration is None
            else initial_concentration
        )
        self.initial_concentration = self._validated_initial_state(initial).copy()
        self.previous_concentration = self.initial_concentration.copy()
        self.previous_tau = self.initial_tau
        self.initial_inventory = problem.model.inventory(self.initial_concentration)
        self.consecutive_passes = 0
        self.check_count = 0
        self.check_interval_tau = (
            self.config.check_interval_s / problem.scales.time_s
        )

    def _validated_shape(self, concentration: ArrayLike) -> FloatArray:
        array = np.asarray(concentration, dtype=np.float64)
        expected = (self.problem.model.n_cells,)
        if array.shape != expected:
            raise ValueError(
                f"concentration must have shape {expected}, got {array.shape}."
            )
        return array

    def _validated_initial_state(self, concentration: ArrayLike) -> FloatArray:
        diagnostics = self._state_diagnostics(self.initial_tau, concentration)
        inventory = self.problem.model.inventory(diagnostics.concentration)
        if not np.isfinite(inventory):
            raise _InvalidModelState(
                "initial concentration has non-finite inventory"
            )
        return diagnostics.concentration

    def _state_diagnostics(
        self,
        tau: float,
        concentration: ArrayLike,
    ) -> _StateDiagnostics:
        current = self._validated_shape(concentration).copy()
        if not np.all(np.isfinite(current)):
            raise _InvalidModelState(
                "concentration contains non-finite values"
            )
        minimum = float(np.min(current))
        maximum = float(np.max(current))
        if minimum <= self.problem.model.config.concentration_floor:
            raise _InvalidModelState(
                "concentration reached the positivity floor: "
                f"min(c)={minimum:.6e}"
            )
        domain_tolerance = self.config.concentration_domain_tolerance_nd
        if (
            minimum < self.domain_min_nd - domain_tolerance
            or maximum > self.domain_max_nd + domain_tolerance
        ):
            raise _InvalidModelState(
                "concentration left the Bernstein domain: "
                f"range=[{minimum:.6g}, {maximum:.6g}], allowed "
                f"[{self.domain_min_nd:.6g}, {self.domain_max_nd:.6g}]"
            )

        try:
            flux = self.problem.model.evaluate_fluxes(tau, current)
        except (ValueError, FloatingPointError) as exc:
            raise _InvalidModelState(
                f"property or flux evaluation failed: {exc}"
            ) from exc
        total_flux = np.asarray(flux.total_flux_faces, dtype=np.float64)
        rhs = -np.diff(total_flux) / self.problem.model.cell_widths
        if not (
            np.all(np.isfinite(total_flux))
            and np.all(np.isfinite(rhs))
        ):
            raise _InvalidModelState(
                "reconstructed total flux or ODE residual is non-finite"
            )
        return _StateDiagnostics(
            concentration=current,
            minimum=minimum,
            maximum=maximum,
            total_flux_faces=total_flux,
            iota=float(flux.iota),
            rhs=rhs,
        )

    def validate_state(
        self,
        tau: float,
        concentration: ArrayLike,
    ) -> FloatArray:
        """Validate a state without changing checkpoint or pass history."""

        return self._state_diagnostics(tau, concentration).concentration.copy()

    def _invalid_check(
        self,
        *,
        tau: float,
        concentration: FloatArray,
        reason: str,
    ) -> SteadyStateCheck:
        finite = np.all(np.isfinite(concentration))
        minimum = float(np.min(concentration)) if finite else float("nan")
        maximum = float(np.max(concentration)) if finite else float("nan")
        inventory_drift = (
            abs(self.problem.model.inventory(concentration) - self.initial_inventory)
            if finite
            else float("nan")
        )
        inventory_relative = (
            inventory_drift / max(abs(self.initial_inventory), np.finfo(float).tiny)
            if finite
            else float("nan")
        )
        self.consecutive_passes = 0
        return SteadyStateCheck(
            check_index=self.check_count,
            tau=tau,
            time_s=tau * self.problem.scales.time_s,
            valid=False,
            failure_reason=reason,
            concentration_change_linf=float("nan"),
            concentration_normalization_scale=float("nan"),
            relative_concentration_change=float("nan"),
            flux_deviation_from_iota_linf=float("nan"),
            flux_normalization_scale=float("nan"),
            relative_flux_nonuniformity=float("nan"),
            rhs_linf=float("nan"),
            relative_rhs_residual=float("nan"),
            passed=False,
            consecutive_passes=0,
            min_concentration_nd=minimum,
            max_concentration_nd=maximum,
            inventory_drift_abs=inventory_drift,
            inventory_drift_relative=inventory_relative,
        )

    def update(self, tau: float, concentration: ArrayLike) -> SteadyStateCheck:
        """Evaluate one state exactly one configured interval after the prior one."""

        current_tau = float(tau)
        if not np.isfinite(current_tau):
            raise ValueError("checkpoint tau must be finite.")
        actual_interval = current_tau - self.previous_tau
        interval_tolerance = 64.0 * np.finfo(np.float64).eps * max(
            1.0,
            abs(current_tau),
            abs(self.previous_tau),
        )
        if not np.isclose(
            actual_interval,
            self.check_interval_tau,
            rtol=0.0,
            atol=interval_tolerance,
        ):
            raise ValueError(
                "SteadyStateMonitor must be updated at fixed intervals: "
                f"expected delta_tau={self.check_interval_tau:.17g}, "
                f"received {actual_interval:.17g}."
            )

        self.check_count += 1
        current = self._validated_shape(concentration).copy()
        try:
            diagnostics = self._state_diagnostics(current_tau, current)
        except _InvalidModelState as exc:
            return self._invalid_check(
                tau=current_tau,
                concentration=current,
                reason=str(exc),
            )
        minimum = diagnostics.minimum
        maximum = diagnostics.maximum
        total_flux = diagnostics.total_flux_faces
        rhs = diagnostics.rhs
        polarization_scale = max(
            float(np.max(np.abs(current - self.initial_concentration))),
            self.config.concentration_noise_nd,
            self.config.concentration_scale_floor_nd,
        )
        concentration_change = float(
            np.max(np.abs(current - self.previous_concentration))
        )
        relative_change = concentration_change / polarization_scale
        flux_scale = max(abs(diagnostics.iota), self.config.flux_scale_floor)
        flux_deviation = float(
            np.max(np.abs(total_flux - diagnostics.iota))
        )
        relative_flux_nonuniformity = flux_deviation / flux_scale
        rhs_linf = float(np.max(np.abs(rhs)))
        relative_rhs_residual = float(
            self.check_interval_tau * rhs_linf / polarization_scale
        )
        passed = bool(
            relative_change < self.config.concentration_relative_tolerance
            and relative_flux_nonuniformity < self.config.flux_relative_tolerance
            and (
                not self.config.require_rhs_residual
                or relative_rhs_residual < self.config.rhs_relative_tolerance
            )
        )
        self.consecutive_passes = (
            self.consecutive_passes + 1 if passed else 0
        )
        inventory_drift = abs(
            self.problem.model.inventory(current) - self.initial_inventory
        )
        inventory_relative = inventory_drift / max(
            abs(self.initial_inventory),
            np.finfo(float).tiny,
        )
        metrics = np.array(
            [
                concentration_change,
                polarization_scale,
                relative_change,
                flux_deviation,
                flux_scale,
                relative_flux_nonuniformity,
                rhs_linf,
                relative_rhs_residual,
                inventory_drift,
                inventory_relative,
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(metrics)):
            return self._invalid_check(
                tau=current_tau,
                concentration=current,
                reason="steady-state diagnostic metrics are non-finite",
            )
        self.previous_concentration = current
        self.previous_tau = current_tau
        return SteadyStateCheck(
            check_index=self.check_count,
            tau=current_tau,
            time_s=current_tau * self.problem.scales.time_s,
            valid=True,
            failure_reason=None,
            concentration_change_linf=concentration_change,
            concentration_normalization_scale=polarization_scale,
            relative_concentration_change=relative_change,
            flux_deviation_from_iota_linf=flux_deviation,
            flux_normalization_scale=flux_scale,
            relative_flux_nonuniformity=relative_flux_nonuniformity,
            rhs_linf=rhs_linf,
            relative_rhs_residual=relative_rhs_residual,
            passed=passed,
            consecutive_passes=self.consecutive_passes,
            min_concentration_nd=minimum,
            max_concentration_nd=maximum,
            inventory_drift_abs=inventory_drift,
            inventory_drift_relative=inventory_relative,
        )


def _solver_statistics(solver) -> tuple[int, int, int]:
    if solver is None:
        return 0, 0, 0
    return (
        int(getattr(solver, "nfev", 0)),
        int(getattr(solver, "njev", 0)),
        int(getattr(solver, "nlu", 0)),
    )


def _monitored_concentration_candidates(
    problem: PreparedBernsteinProblem,
    concentration: FloatArray,
) -> FloatArray:
    """Return left trace, cell averages, and right trace."""

    state = np.asarray(concentration, dtype=np.float64)
    if state.shape != (problem.model.n_cells,):
        raise ValueError("concentration has the wrong shape for monitoring.")
    x_cells = problem.model.x_cells
    left_gradient = (state[1] - state[0]) / (x_cells[1] - x_cells[0])
    right_gradient = (state[-1] - state[-2]) / (
        x_cells[-1] - x_cells[-2]
    )
    left_trace = float(
        state[0] + (problem.model.x_faces[0] - x_cells[0]) * left_gradient
    )
    right_trace = float(
        state[-1]
        + (problem.model.x_faces[-1] - x_cells[-1]) * right_gradient
    )
    return np.concatenate(([left_trace], state, [right_trace]))


def minimum_monitored_concentration(
    problem: PreparedBernsteinProblem,
    concentration: FloatArray,
) -> tuple[float, int, float]:
    """Return the minimum over cells and linear boundary traces.

    Cell averages alone locate the boundary depletion point at a mesh-dependent
    half-cell position. Linear extrapolation from the two nearest cell centers
    supplies a second-order boundary trace on smooth profiles and triggers the
    voltage-singularity proxy before any cell average becomes nonpositive.
    The returned cell index is the nearest cell when a boundary is limiting.
    """

    candidates = _monitored_concentration_candidates(problem, concentration)
    selected = int(np.argmin(candidates))
    if selected == 0:
        return float(candidates[0]), 0, float(problem.model.x_faces[0])
    if selected == candidates.size - 1:
        return (
            float(candidates[-1]),
            problem.model.n_cells - 1,
            float(problem.model.x_faces[-1]),
        )
    cell_index = selected - 1
    return (
        float(candidates[selected]),
        cell_index,
        float(problem.model.x_cells[cell_index]),
    )


def _observation_schedule_tau(
    problem: PreparedBernsteinProblem,
    config: SteadyStateConfig,
    *,
    tau_start: float,
    tau_bound: float,
    observation_times_s: ArrayLike | None,
) -> FloatArray:
    """Return a validated schedule used only for stored observations."""

    scale = problem.scales.time_s
    tolerance = 64.0 * np.finfo(np.float64).eps * max(
        1.0,
        abs(tau_start),
        abs(tau_bound),
    )
    if observation_times_s is None:
        interval_tau = config.check_interval_s / scale
        span = tau_bound - tau_start
        regular_count = int(np.floor(span / interval_tau + tolerance))
        schedule = (
            tau_start
            + np.arange(regular_count + 1, dtype=np.float64) * interval_tau
        )
        if schedule[-1] < tau_bound - tolerance:
            schedule = np.append(schedule, tau_bound)
        else:
            schedule[-1] = tau_bound
        return schedule

    times_s = np.asarray(observation_times_s, dtype=np.float64)
    if times_s.ndim != 1 or times_s.size < 1:
        raise ValueError(
            "observation_times_s must be a nonempty one-dimensional array."
        )
    if not np.all(np.isfinite(times_s)) or np.any(np.diff(times_s) <= 0.0):
        raise ValueError(
            "observation_times_s must be finite and strictly increasing."
        )
    schedule = times_s / scale
    if not np.isclose(schedule[0], tau_start, rtol=0.0, atol=tolerance):
        raise ValueError(
            "observation_times_s must begin at the problem start time."
        )
    if schedule[-1] > tau_bound + tolerance:
        raise ValueError("observation_times_s extends beyond max_time_s.")
    schedule = schedule.copy()
    schedule[0] = tau_start
    if np.isclose(schedule[-1], tau_bound, rtol=0.0, atol=tolerance):
        schedule[-1] = tau_bound
    return schedule


def _first_concentration_limit_event(
    dense_output,
    *,
    tau_old: float,
    state_old: FloatArray,
    tau_new: float,
    state_new: FloatArray,
    threshold: float,
    scan_substeps: int,
    root_tolerance_tau: float,
    minimum_function: Callable[[FloatArray], float],
    candidate_function: Callable[[FloatArray], FloatArray],
) -> tuple[float, FloatArray] | None:
    """Locate the first accepted-step crossing of min(c)-threshold.

    SciPy's BDF and Radau dense outputs are low-degree polynomials.  Their
    monitored cell and boundary-trace concentrations are therefore
    polynomials too.  We reconstruct each candidate polynomial, partition it
    at every real stationary point, and root-find the first downward crossing.
    This catches a crossing followed by recovery within one accepted step,
    which a fixed scan alone cannot guarantee.  The configured scan remains a
    fallback for test doubles or an unrecognized dense-output implementation.
    """

    from scipy.optimize import brentq

    old_value = float(minimum_function(state_old) - threshold)
    if old_value <= 0.0:
        return tau_old, state_old.copy()

    degree: int | None = None
    if hasattr(dense_output, "Q"):
        q = np.asarray(dense_output.Q)
        if q.ndim == 2:
            degree = int(q.shape[1])
    elif hasattr(dense_output, "D"):
        d = np.asarray(dense_output.D)
        if d.ndim == 2:
            degree = int(d.shape[0] - 1)
    elif hasattr(dense_output, "order"):
        degree = int(dense_output.order)
    if degree is not None and not 1 <= degree <= 8:
        degree = None

    if degree is not None:
        normalized_nodes = 0.5 * (
            1.0
            - np.cos(np.linspace(0.0, np.pi, degree + 1, dtype=np.float64))
        )
        step_span = float(tau_new - tau_old)
        sample_states = []
        for node_index, node in enumerate(normalized_nodes):
            if node_index == 0:
                state = state_old
            elif node_index == normalized_nodes.size - 1:
                state = state_new
            else:
                state = np.asarray(
                    dense_output(tau_old + float(node) * step_span),
                    dtype=np.float64,
                )
            sample_states.append(
                np.asarray(candidate_function(state), dtype=np.float64)
            )
        candidate_samples = np.vstack(sample_states)
        vandermonde = np.polynomial.polynomial.polyvander(
            normalized_nodes,
            degree,
        )
        coefficients = np.linalg.solve(vandermonde, candidate_samples)
        coefficients[0, :] -= threshold
        value_tolerance = (
            256.0
            * np.finfo(np.float64).eps
            * max(1.0, float(np.max(np.abs(candidate_samples))))
        )
        # On z in [0, 1], c0 - sum(|ck|, k>=1) is a rigorous power-basis
        # lower bound (up to roundoff).  Almost every interior cell is far
        # from depletion, so this removes them before any scalar polynomial
        # root work and keeps production runs fast.
        polynomial_lower_bounds = coefficients[0, :] - np.sum(
            np.abs(coefficients[1:, :]),
            axis=0,
        )
        possible_crossings = np.flatnonzero(
            polynomial_lower_bounds <= value_tolerance
        )
        normalized_root_tolerance = min(
            0.5,
            max(
                root_tolerance_tau / step_span,
                64.0 * np.finfo(np.float64).eps,
            ),
        )
        first_root = float("inf")
        for candidate_index in possible_crossings:
            polynomial = coefficients[:, candidate_index]
            derivative = np.polynomial.polynomial.polyder(polynomial)
            stationary = np.polynomial.polynomial.polyroots(derivative)
            real_stationary = sorted(
                float(root.real)
                for root in stationary
                if (
                    abs(float(root.imag))
                    <= 1e-9 * max(1.0, abs(float(root.real)))
                    and 0.0 < float(root.real) < 1.0
                )
            )
            partition = [0.0, *real_stationary, 1.0]
            for left, right in zip(partition[:-1], partition[1:]):
                left_value = float(
                    np.polynomial.polynomial.polyval(left, polynomial)
                )
                right_value = float(
                    np.polynomial.polynomial.polyval(right, polynomial)
                )
                if left_value <= value_tolerance:
                    candidate_root = left
                elif right_value > value_tolerance:
                    continue
                elif right_value < 0.0:
                    candidate_root = float(
                        brentq(
                            lambda value: float(
                                np.polynomial.polynomial.polyval(
                                    value,
                                    polynomial,
                                )
                            ),
                            left,
                            right,
                            xtol=normalized_root_tolerance,
                            rtol=4.0 * np.finfo(np.float64).eps,
                        )
                    )
                else:
                    candidate_root = right
                first_root = min(first_root, candidate_root)
                break

        if np.isfinite(first_root):
            event_tau = tau_old + first_root * step_span
            event_state = np.asarray(
                dense_output(event_tau),
                dtype=np.float64,
            ).copy()
            return float(event_tau), event_state
        return None

    scan_tau = np.linspace(
        tau_old,
        tau_new,
        scan_substeps + 1,
        dtype=np.float64,
    )
    scan_values = np.empty(scan_tau.size, dtype=np.float64)
    scan_values[0] = old_value
    for index in range(1, scan_tau.size):
        if index == scan_tau.size - 1:
            state = state_new
        else:
            state = np.asarray(dense_output(float(scan_tau[index])))
        scan_values[index] = float(minimum_function(state) - threshold)

    crossed = np.flatnonzero(scan_values[1:] <= 0.0)
    if crossed.size == 0:
        return None
    right_index = int(crossed[0] + 1)
    left_index = right_index - 1
    left_tau = float(scan_tau[left_index])
    right_tau = float(scan_tau[right_index])

    def event_function(tau: float) -> float:
        state = np.asarray(dense_output(float(tau)), dtype=np.float64)
        return float(minimum_function(state) - threshold)

    if scan_values[right_index] == 0.0:
        event_tau = right_tau
    else:
        event_tau = float(
            brentq(
                event_function,
                left_tau,
                right_tau,
                xtol=max(root_tolerance_tau, np.finfo(np.float64).tiny),
                rtol=4.0 * np.finfo(np.float64).eps,
            )
        )
    event_state = np.asarray(
        dense_output(event_tau),
        dtype=np.float64,
    ).copy()
    return event_tau, event_state


def solve_until_steady(
    problem: PreparedBernsteinProblem,
    *,
    config: SteadyStateConfig | None = None,
    max_time_s: float | None = None,
    observation_times_s: ArrayLike | None = None,
    method: SolverMethod = "BDF",
    rtol: float = 1e-7,
    atol: float = 1e-9,
    max_step: float = np.inf,
) -> SteadyStateSolveResult:
    """Integrate once and sample dense output on independent fixed schedules.

    SciPy's low-level BDF/Radau stepper is used so the implicit solver is not
    restarted at every checkpoint. Adaptive steps determine integration work,
    but never determine whether the steady-state condition passes. Requested
    observations are evaluated from the accepted-step dense interpolant and
    may use a different cadence from the steady-state checks.

    The first accepted-step crossing of ``concentration_stop_nd`` terminates
    with ``status='concentration_limited'``. The off-grid event state is stored
    separately; only strictly pre-event observations are returned.
    """

    active_config = SteadyStateConfig() if config is None else config
    if method not in {"BDF", "Radau"}:
        raise ValueError("method must be 'BDF' or 'Radau'.")
    for name, value in {"rtol": rtol, "atol": atol}.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if np.isnan(max_step) or max_step <= 0.0:
        raise ValueError("max_step must be positive and not NaN.")

    try:
        from scipy.integrate import BDF, Radau
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("SciPy is required for solve_until_steady().") from exc

    tau_start = float(problem.tau_eval[0])
    default_max_time_s = float(problem.tau_eval[-1] * problem.scales.time_s)
    active_max_time_s = (
        default_max_time_s if max_time_s is None else float(max_time_s)
    )
    start_time_s = tau_start * problem.scales.time_s
    if (
        not np.isfinite(active_max_time_s)
        or active_max_time_s <= start_time_s
    ):
        raise ValueError("max_time_s must be finite and after the initial time.")
    tau_bound = active_max_time_s / problem.scales.time_s
    hard_floor = float(problem.model.config.concentration_floor)
    if active_config.concentration_stop_nd <= hard_floor:
        raise ValueError(
            "concentration_stop_nd must exceed the model's hard numerical "
            f"floor ({hard_floor:.6g})."
        )
    observation_tau = _observation_schedule_tau(
        problem,
        active_config,
        tau_start=tau_start,
        tau_bound=tau_bound,
        observation_times_s=observation_times_s,
    )

    stored_tau: list[float] = []
    stored_states: list[FloatArray] = []
    checks: list[SteadyStateCheck] = []
    monitor: SteadyStateMonitor | None = None
    solver = None
    final_status: StopStatus | None = None
    final_message = ""
    termination_tau = tau_start
    solver_class = BDF if method == "BDF" else Radau
    n_steps = 0
    n_step_restarts = 0
    accumulated_nfev = 0
    accumulated_njev = 0
    accumulated_nlu = 0
    termination_state = problem.initial_concentration.copy()
    limit_event_tau = float("nan")
    limit_event_state: FloatArray | None = None
    limit_event_cell = -1
    limit_event_x = float("nan")
    limit_event_minimum = float("nan")
    domain_minimum_nd = (
        problem.transport.concentration_min_mol_m3
        / problem.scales.concentration_mol_m3
    )
    domain_maximum_nd = (
        problem.transport.concentration_max_mol_m3
        / problem.scales.concentration_mol_m3
    )

    def monitored_minimum(concentration: FloatArray) -> float:
        return minimum_monitored_concentration(
            problem,
            concentration,
        )[0]

    def monitored_candidates(concentration: FloatArray) -> FloatArray:
        return _monitored_concentration_candidates(problem, concentration)

    try:
        monitor = SteadyStateMonitor(problem, active_config)
    except _InvalidModelState as exc:
        final_status = "invalid"
        final_message = f"Initial model state is invalid: {exc}"

    def guarded_rhs(tau: float, concentration: FloatArray) -> FloatArray:
        concentration_array = np.asarray(concentration, dtype=np.float64)
        minimum = float(np.min(concentration_array))
        maximum = float(np.max(concentration_array))
        if minimum <= hard_floor:
            raise _TrialConcentrationFloor(minimum)
        domain_tolerance = active_config.concentration_domain_tolerance_nd
        if (
            minimum < domain_minimum_nd - domain_tolerance
            or maximum > domain_maximum_nd + domain_tolerance
        ):
            raise _TrialConcentrationDomain(
                minimum,
                maximum,
                domain_minimum_nd,
                domain_maximum_nd,
            )
        try:
            return np.asarray(
                problem.model.rhs(tau, concentration_array),
                dtype=np.float64,
            )
        except _InvalidModelState:
            raise
        except (ValueError, FloatingPointError) as exc:
            raise _InvalidModelState(str(exc)) from exc

    effective_max_step = float("inf")
    active_solver_max_step = float("inf")

    def construct_solver(
        initial_tau: float,
        initial_state: FloatArray,
        step_bound: float,
    ):
        initial_rhs = guarded_rhs(initial_tau, initial_state)
        decreasing = initial_rhs < 0.0
        increasing = initial_rhs > 0.0
        estimated_times: list[float] = []
        first_step = None
        if np.any(decreasing):
            estimated_to_limit = np.min(
                (
                    initial_state[decreasing]
                    - active_config.concentration_stop_nd
                )
                / (-initial_rhs[decreasing])
            )
            if np.isfinite(estimated_to_limit) and estimated_to_limit > 0.0:
                estimated_times.append(float(estimated_to_limit))
        if np.any(increasing):
            estimated_to_domain_maximum = np.min(
                (domain_maximum_nd - initial_state[increasing])
                / initial_rhs[increasing]
            )
            if (
                np.isfinite(estimated_to_domain_maximum)
                and estimated_to_domain_maximum > 0.0
            ):
                estimated_times.append(float(estimated_to_domain_maximum))
        if estimated_times:
            first_step = min(
                step_bound,
                0.25 * min(estimated_times),
                tau_bound - initial_tau,
            )
        return solver_class(
            guarded_rhs,
            initial_tau,
            initial_state.copy(),
            tau_bound,
            max_step=step_bound,
            rtol=float(rtol),
            atol=float(atol),
            vectorized=False,
            first_step=first_step,
        )

    if monitor is not None:
        effective_max_step = min(
            float(max_step),
            monitor.check_interval_tau,
        )
        active_solver_max_step = effective_max_step
        while solver is None and final_status is None:
            try:
                solver = construct_solver(
                    tau_start,
                    problem.initial_concentration.copy(),
                    active_solver_max_step,
                )
            except (
                _TrialConcentrationFloor,
                _TrialConcentrationDomain,
            ) as exc:
                n_step_restarts += 1
                if n_step_restarts > active_config.maximum_step_restarts:
                    if isinstance(exc, _TrialConcentrationDomain):
                        final_status = "invalid"
                        final_message = (
                            "Bounded initialization retries confirmed that "
                            "the trajectory cannot continue inside the "
                            "supplied Bernstein concentration domain: "
                            f"{exc}"
                        )
                    else:
                        final_status = "solver_failed"
                        final_message = (
                            "Integrator initialization exhausted bounded "
                            "step-size retries after inadmissible implicit "
                            f"trial states: {exc}"
                        )
                    break
                minimum_step = max(
                    active_config.event_time_tolerance_s
                    / problem.scales.time_s,
                    64.0 * np.finfo(np.float64).eps,
                )
                active_solver_max_step = max(
                    0.25 * active_solver_max_step,
                    minimum_step,
                )
            except _InvalidModelState as exc:
                final_status = "invalid"
                final_message = (
                    "Integrator initialization encountered an invalid model "
                    f"state: {exc}"
                )
            except Exception as exc:  # pragma: no cover - SciPy boundary
                final_status = "solver_failed"
                final_message = f"Integrator initialization failed: {exc}"

    if monitor is not None and final_status is None:
        initial_minimum, initial_cell, initial_x = (
            minimum_monitored_concentration(
                problem,
                problem.initial_concentration,
            )
        )
        if initial_minimum <= active_config.concentration_stop_nd:
            final_status = "concentration_limited"
            final_message = (
                "Initial concentration is at or below the configured "
                "concentration-limit threshold."
            )
            termination_tau = tau_start
            limit_event_tau = tau_start
            limit_event_state = problem.initial_concentration.copy()
            limit_event_cell = initial_cell
            limit_event_x = initial_x
            limit_event_minimum = initial_minimum

    observation_index = 0
    if final_status is None:
        stored_tau.append(tau_start)
        stored_states.append(problem.initial_concentration.copy())
        observation_index = 1

    next_checkpoint_index = 1
    next_checkpoint = (
        tau_start + next_checkpoint_index * monitor.check_interval_tau
        if monitor is not None
        else float("inf")
    )
    time_tolerance = 64.0 * np.finfo(np.float64).eps * max(
        1.0,
        abs(tau_bound),
    )
    terminate = final_status is not None
    while (
        not terminate
        and monitor is not None
        and solver is not None
        and solver.status == "running"
    ):
        step_start_tau = float(solver.t)
        step_start_state = np.asarray(solver.y, dtype=np.float64).copy()
        try:
            step_message = solver.step()
        except (
            _TrialConcentrationFloor,
            _TrialConcentrationDomain,
        ) as trial_error:
            old_nfev, old_njev, old_nlu = _solver_statistics(solver)
            accumulated_nfev += old_nfev
            accumulated_njev += old_njev
            accumulated_nlu += old_nlu
            n_step_restarts += 1
            if n_step_restarts > active_config.maximum_step_restarts:
                if isinstance(trial_error, _TrialConcentrationDomain):
                    final_status = "invalid"
                    final_message = (
                        "Bounded retries confirmed that the trajectory "
                        "cannot continue inside the supplied Bernstein "
                        f"concentration domain: {trial_error}"
                    )
                else:
                    final_status = "solver_failed"
                    final_message = (
                        "The implicit solver exhausted bounded step-size "
                        "retries after inadmissible trial concentrations "
                        "before a physical event could be bracketed: "
                        f"{trial_error}"
                    )
                termination_tau = step_start_tau
                termination_state = step_start_state
                solver = None
                break
            reduced_max_step = 0.25 * active_solver_max_step
            try:
                start_rhs = np.asarray(
                    problem.model.rhs(step_start_tau, step_start_state),
                    dtype=np.float64,
                )
            except (ValueError, FloatingPointError) as exc:
                final_status = "invalid"
                final_message = (
                    "The last accepted state became invalid during a "
                    f"positivity-step restart: {exc}"
                )
                termination_tau = step_start_tau
                termination_state = step_start_state
                solver = None
                break
            decreasing = start_rhs < 0.0
            increasing = start_rhs > 0.0
            estimated_times = []
            if np.any(decreasing):
                estimated_to_limit = np.min(
                    (
                        step_start_state[decreasing]
                        - active_config.concentration_stop_nd
                    )
                    / (-start_rhs[decreasing])
                )
                if np.isfinite(estimated_to_limit) and estimated_to_limit > 0.0:
                    estimated_times.append(float(estimated_to_limit))
            if np.any(increasing):
                estimated_to_domain_maximum = np.min(
                    (domain_maximum_nd - step_start_state[increasing])
                    / start_rhs[increasing]
                )
                if (
                    np.isfinite(estimated_to_domain_maximum)
                    and estimated_to_domain_maximum > 0.0
                ):
                    estimated_times.append(
                        float(estimated_to_domain_maximum)
                    )
            if estimated_times:
                reduced_max_step = min(
                    reduced_max_step,
                    0.5 * min(estimated_times),
                )
            minimum_step = max(
                active_config.event_time_tolerance_s
                / problem.scales.time_s,
                64.0
                * np.finfo(np.float64).eps
                * max(1.0, abs(step_start_tau)),
            )
            active_solver_max_step = max(reduced_max_step, minimum_step)
            solver = None
            while solver is None and final_status is None:
                try:
                    solver = construct_solver(
                        step_start_tau,
                        step_start_state,
                        active_solver_max_step,
                    )
                except (
                    _TrialConcentrationFloor,
                    _TrialConcentrationDomain,
                ) as restart_error:
                    n_step_restarts += 1
                    if (
                        n_step_restarts
                        > active_config.maximum_step_restarts
                    ):
                        if isinstance(
                            restart_error,
                            _TrialConcentrationDomain,
                        ):
                            final_status = "invalid"
                            final_message = (
                                "Bounded retries confirmed that the "
                                "trajectory cannot continue inside the "
                                "supplied Bernstein concentration domain: "
                                f"{restart_error}"
                            )
                        else:
                            final_status = "solver_failed"
                            final_message = (
                                "Integrator restart exhausted bounded "
                                "step-size retries after inadmissible "
                                f"implicit trial states: {restart_error}"
                            )
                        termination_tau = step_start_tau
                        termination_state = step_start_state
                        break
                    active_solver_max_step = max(
                        0.25 * active_solver_max_step,
                        minimum_step,
                    )
                except Exception as exc:  # pragma: no cover - SciPy boundary
                    final_status = "solver_failed"
                    final_message = (
                        "Integrator restart after a trial-domain excursion "
                        "failed: "
                        f"{exc}"
                    )
                    termination_tau = step_start_tau
                    termination_state = step_start_state
                    break
            if final_status is not None:
                solver = None
                break
            continue
        except _InvalidModelState as exc:
            final_status = "invalid"
            final_message = f"Integrator encountered an invalid model state: {exc}"
            termination_tau = float(getattr(solver, "t", stored_tau[-1]))
            break
        except Exception as exc:  # pragma: no cover - defensive SciPy boundary
            final_status = "solver_failed"
            final_message = f"Integrator raised an exception: {exc}"
            termination_tau = float(getattr(solver, "t", stored_tau[-1]))
            break

        if solver.status == "failed":
            final_status = "solver_failed"
            final_message = str(step_message or "SciPy stepper reported failure.")
            termination_tau = float(solver.t)
            break
        n_steps += 1
        termination_state = np.asarray(solver.y, dtype=np.float64).copy()

        try:
            dense_output = solver.dense_output()
        except Exception as exc:  # pragma: no cover - defensive SciPy boundary
            final_status = "solver_failed"
            final_message = f"Dense-output construction failed: {exc}"
            termination_tau = float(solver.t)
            break
        event = _first_concentration_limit_event(
            dense_output,
            tau_old=step_start_tau,
            state_old=step_start_state,
            tau_new=float(solver.t),
            state_new=np.asarray(solver.y, dtype=np.float64),
            threshold=active_config.concentration_stop_nd,
            scan_substeps=active_config.event_scan_substeps,
            root_tolerance_tau=(
                active_config.event_time_tolerance_s
                / problem.scales.time_s
            ),
            minimum_function=monitored_minimum,
            candidate_function=monitored_candidates,
        )
        pending_event_tau = event[0] if event is not None else float("inf")

        def state_at(target_tau: float) -> FloatArray:
            if np.isclose(
                target_tau,
                float(solver.t),
                rtol=0.0,
                atol=time_tolerance,
            ):
                return np.asarray(solver.y, dtype=np.float64).copy()
            return np.asarray(
                dense_output(target_tau),
                dtype=np.float64,
            ).copy()

        while not terminate:
            next_observation = (
                float(observation_tau[observation_index])
                if observation_index < observation_tau.size
                and observation_tau[observation_index]
                <= solver.t + time_tolerance
                else float("inf")
            )
            available_checkpoint = (
                next_checkpoint
                if next_checkpoint <= solver.t + time_tolerance
                and next_checkpoint <= tau_bound + time_tolerance
                else float("inf")
            )
            earliest = min(
                next_observation,
                available_checkpoint,
                pending_event_tau,
            )
            if not np.isfinite(earliest):
                break

            # A concentration-limit event takes precedence over an observation
            # or steady check at the same time. The event profile is retained
            # separately and is never inserted into the safe observation grid.
            if pending_event_tau <= earliest + time_tolerance:
                if event is None:  # pragma: no cover - internal guard
                    raise RuntimeError("Missing concentration-limit event.")
                limit_event_tau, limit_event_state = event
                (
                    limit_event_minimum,
                    limit_event_cell,
                    limit_event_x,
                ) = minimum_monitored_concentration(
                    problem,
                    limit_event_state,
                )
                termination_tau = limit_event_tau
                termination_state = limit_event_state.copy()
                final_status = "concentration_limited"
                final_message = (
                    "Concentration reached the configured current-limit "
                    f"threshold c_nd={active_config.concentration_stop_nd:.6g}."
                )
                terminate = True
                break

            if next_observation <= earliest + time_tolerance:
                try:
                    observation_state = monitor.validate_state(
                        next_observation,
                        state_at(next_observation),
                    )
                except _InvalidModelState as exc:
                    final_status = "invalid"
                    final_message = f"Observation state is invalid: {exc}"
                    termination_tau = next_observation
                    termination_state = state_at(next_observation)
                    terminate = True
                    break
                observation_minimum, observation_cell, observation_x = (
                    minimum_monitored_concentration(
                        problem,
                        observation_state,
                    )
                )
                if observation_minimum <= active_config.concentration_stop_nd:
                    limit_event_tau = next_observation
                    limit_event_state = observation_state.copy()
                    limit_event_cell = observation_cell
                    limit_event_x = observation_x
                    limit_event_minimum = observation_minimum
                    termination_tau = next_observation
                    termination_state = observation_state.copy()
                    final_status = "concentration_limited"
                    final_message = (
                        "Concentration reached the configured current-limit "
                        "threshold at an observation time."
                    )
                    terminate = True
                    break
                stored_tau.append(next_observation)
                stored_states.append(observation_state)
                observation_index += 1

            if (
                not terminate
                and available_checkpoint <= earliest + time_tolerance
            ):
                checkpoint_tau = min(available_checkpoint, tau_bound)
                checkpoint_state = state_at(checkpoint_tau)
                checkpoint_minimum, checkpoint_cell, checkpoint_x = (
                    minimum_monitored_concentration(
                        problem,
                        checkpoint_state,
                    )
                )
                if checkpoint_minimum <= active_config.concentration_stop_nd:
                    limit_event_tau = checkpoint_tau
                    limit_event_state = checkpoint_state.copy()
                    limit_event_cell = checkpoint_cell
                    limit_event_x = checkpoint_x
                    limit_event_minimum = checkpoint_minimum
                    termination_tau = checkpoint_tau
                    termination_state = checkpoint_state.copy()
                    final_status = "concentration_limited"
                    final_message = (
                        "Concentration reached the configured current-limit "
                        "threshold at a steady-state checkpoint."
                    )
                    terminate = True
                    break
                try:
                    check = monitor.update(checkpoint_tau, checkpoint_state)
                except Exception as exc:  # pragma: no cover - contract guard
                    final_status = "solver_failed"
                    final_message = (
                        "Fixed-checkpoint evaluation violated the monitor "
                        f"contract: {exc}"
                    )
                    termination_tau = checkpoint_tau
                    termination_state = checkpoint_state
                    terminate = True
                    break
                checks.append(check)
                if not check.valid:
                    final_status = "invalid"
                    final_message = (
                        check.failure_reason or "Invalid checkpoint state."
                    )
                    termination_tau = checkpoint_tau
                    termination_state = checkpoint_state
                    terminate = True
                    break
                if (
                    check.consecutive_passes
                    >= active_config.consecutive_checks_required
                ):
                    final_status = "steady"
                    final_message = (
                        "Steady-state tolerances passed at "
                        f"{active_config.consecutive_checks_required} "
                        "consecutive fixed checkpoints."
                    )
                    termination_tau = checkpoint_tau
                    termination_state = checkpoint_state
                    terminate = True
                    break
                next_checkpoint_index += 1
                next_checkpoint = (
                    tau_start
                    + next_checkpoint_index * monitor.check_interval_tau
                )

    if final_status is None:
        if solver is not None and solver.status == "failed":
            final_status = "solver_failed"
            final_message = "SciPy stepper reported failure."
            termination_tau = float(getattr(solver, "t", stored_tau[-1]))
        else:
            termination_tau = tau_bound
            if (
                solver is not None
                and monitor is not None
                and solver.status == "finished"
            ):
                try:
                    terminal_state = monitor.validate_state(tau_bound, solver.y)
                except _InvalidModelState as exc:
                    final_status = "invalid"
                    final_message = (
                        "The maximum-time state is invalid: "
                        f"{exc}"
                    )
                else:
                    termination_state = terminal_state
            if final_status is None:
                final_status = "max_time"
                final_message = (
                    "Maximum time was reached before the required consecutive "
                    "steady-state checks passed."
                )

    nfev, njev, nlu = _solver_statistics(solver)
    nfev += accumulated_nfev
    njev += accumulated_njev
    nlu += accumulated_nlu
    tau_array = np.asarray(stored_tau, dtype=np.float64)
    concentration_array = (
        np.column_stack(stored_states)
        if stored_states
        else np.empty((problem.model.n_cells, 0), dtype=np.float64)
    )
    concentration_limit_reached = final_status == "concentration_limited"
    if concentration_limit_reached and limit_event_state is not None:
        event_time_s = limit_event_tau * problem.scales.time_s
        event_x_nd = limit_event_x
        event_minimum = limit_event_minimum
    else:
        event_time_s = float("nan")
        event_x_nd = float("nan")
        event_minimum = float("nan")
        limit_event_tau = float("nan")
        limit_event_cell = -1
    return SteadyStateSolveResult(
        status=final_status,
        message=final_message,
        tau=tau_array,
        time_s=tau_array * problem.scales.time_s,
        concentration_nd=concentration_array,
        checks=tuple(checks),
        method=method,
        config=active_config,
        termination_time_s=termination_tau * problem.scales.time_s,
        nfev=nfev,
        njev=njev,
        nlu=nlu,
        n_steps=n_steps,
        n_step_restarts=n_step_restarts,
        termination_concentration_nd=termination_state,
        concentration_limit_reached=concentration_limit_reached,
        limit_event_time_s=event_time_s,
        limit_event_tau=limit_event_tau,
        limit_event_cell_index=limit_event_cell,
        limit_event_x_nd=event_x_nd,
        limit_event_min_concentration_nd=event_minimum,
    )


__all__ = [
    "SteadyStateCheck",
    "SteadyStateConfig",
    "SteadyStateMonitor",
    "SteadyStateSolveResult",
    "minimum_monitored_concentration",
    "solve_until_steady",
]

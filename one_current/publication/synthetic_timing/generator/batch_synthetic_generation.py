"""Batch synthetic-data generation for the validated nondimensional ODE.

Only ``D_0..D_3`` and ``t_plus_0..t_plus_3`` are streamed from the source
CSV.  The density curve is fixed to the user-supplied coefficients and uses
the complete analytic derivative in :class:`CubicBernsteinDensityLaw`; the
legacy COMSOL ``1/6`` derivative error is never applied.

For every CSV row, eight strictly interior dimensionless currents are sampled,
one from each equal-width stratum of ``iota in [0, 5]``.  Every current is
integrated independently with the corrected-density finite-volume ODE and the
fixed-checkpoint steady-state driver. Accepted-step dense output is sampled at
a separate uniform experimental cadence. High-current cases stop at the first
configured concentration-depletion event. Early-stop tails are padded only
with NaN and accompanied by an explicit validity mask.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from typing import Iterator, Literal
import uuid
import zipfile

import numpy as np
from numpy.typing import NDArray
import scipy

from electrolyte_mol import PhysicalScales
from nondimensional_bernstein_pde import (
    CubicBernsteinDensityLaw,
    CubicBernsteinTransport,
    PreparedCurrentBatch,
    prepare_constant_current_cases,
)
from steady_state_stop import (
    SteadyStateConfig,
    SteadyStateSolveResult,
    solve_until_steady,
)
from stratified_current_sampling import (
    CURRENT_SAMPLER_VERSION,
    DEFAULT_GLOBAL_SEED,
    StratifiedCurrentDesign,
    build_stratified_current_design,
)


FloatArray = NDArray[np.float64]
OutputDType = Literal["float32", "float64"]
SolverMethod = Literal["BDF", "Radau"]
DerivedFieldPolicy = Literal["none", "all"]

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_CSV = PROJECT_ROOT / "hopsy_samples2.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "synthetic_batch"
GENERATOR_VERSION = "corrected-density-batch-v2-depletion-safe"
ARTIFACT_SCHEMA_VERSION = 2
DEPLETION_MONITOR_KIND = (
    "minimum_of_cell_averages_and_linear_boundary_traces"
)

REQUIRED_D_COLUMNS = tuple(f"D_{index}" for index in range(4))
REQUIRED_T_COLUMNS = tuple(f"t_plus_{index}" for index in range(4))
REQUIRED_TRANSPORT_COLUMNS = REQUIRED_D_COLUMNS + REQUIRED_T_COLUMNS

FIXED_RHO_COEFFICIENTS_01 = (
    0.084741,
    0.218525,
    0.431779,
    0.698133,
)

N_STRATIFIED_CURRENTS = 8
IOTA_MIN = 0.0
IOTA_MAX = 5.0
DEFAULT_N_CELLS = 1160
DEFAULT_MAX_TIME_S = 36_000.0
DEFAULT_CHECK_INTERVAL_S = 240.0
DEFAULT_OBSERVATION_INTERVAL_S = 240.0
DEFAULT_RTOL = 1e-7
DEFAULT_ATOL = 1e-9
DEFAULT_STEADY_TOLERANCE = 1e-3
DEFAULT_CONSECUTIVE_CHECKS = 3
DEFAULT_CONCENTRATION_STOP_ND = 1e-4
DEFAULT_EVENT_TIME_TOLERANCE_S = 1e-6
DEFAULT_EVENT_SCAN_SUBSTEPS = 8
DEFAULT_MAXIMUM_STEP_RESTARTS = 12


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TransportParameterRow:
    """One transport realization streamed from the coefficient CSV."""

    material_sample_id: int
    d_coefficients_01: tuple[float, float, float, float]
    t_plus_coefficients_01: tuple[float, float, float, float]

    @property
    def source_line_number(self) -> int:
        """One-based physical CSV line, including the header as line one."""

        return self.material_sample_id + 2

    def to_dict(self) -> dict[str, object]:
        return {
            "material_sample_id": self.material_sample_id,
            "source_line_number": self.source_line_number,
            "D_coefficients_01": list(self.d_coefficients_01),
            "t_plus_coefficients_01": list(self.t_plus_coefficients_01),
        }


@dataclass(frozen=True)
class BatchGenerationConfig:
    """Reproducible numerical and storage configuration for one batch run."""

    source_csv: Path = DEFAULT_SOURCE_CSV
    output_dir: Path = DEFAULT_OUTPUT_DIR
    start_row: int = 0
    n_rows: int | None = 1
    n_cells: int = DEFAULT_N_CELLS
    global_seed: int = DEFAULT_GLOBAL_SEED
    max_time_s: float = DEFAULT_MAX_TIME_S
    check_interval_s: float = DEFAULT_CHECK_INTERVAL_S
    observation_interval_s: float = DEFAULT_OBSERVATION_INTERVAL_S
    method: SolverMethod = "BDF"
    rtol: float = DEFAULT_RTOL
    atol: float = DEFAULT_ATOL
    concentration_relative_tolerance: float = DEFAULT_STEADY_TOLERANCE
    flux_relative_tolerance: float = DEFAULT_STEADY_TOLERANCE
    consecutive_checks_required: int = DEFAULT_CONSECUTIVE_CHECKS
    concentration_noise_nd: float = 0.0
    concentration_scale_floor_nd: float = 1e-8
    flux_scale_floor: float = 1e-8
    concentration_stop_nd: float = DEFAULT_CONCENTRATION_STOP_ND
    event_time_tolerance_s: float = DEFAULT_EVENT_TIME_TOLERANCE_S
    event_scan_substeps: int = DEFAULT_EVENT_SCAN_SUBSTEPS
    maximum_step_restarts: int = DEFAULT_MAXIMUM_STEP_RESTARTS
    output_dtype: OutputDType = "float32"
    store_derived_fields: DerivedFieldPolicy = "none"
    compressed: bool = True
    require_all_currents_steady: bool = True
    resume: bool = True
    workers: int = 1
    dry_run: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_csv", Path(self.source_csv).resolve())
        object.__setattr__(self, "output_dir", Path(self.output_dir).resolve())
        integer_minimums = {
            "start_row": (self.start_row, 0),
            "n_cells": (self.n_cells, 3),
            "global_seed": (self.global_seed, 0),
            "consecutive_checks_required": (
                self.consecutive_checks_required,
                1,
            ),
            "event_scan_substeps": (self.event_scan_substeps, 1),
            "maximum_step_restarts": (self.maximum_step_restarts, 1),
            "workers": (self.workers, 1),
        }
        for name, (value, minimum) in integer_minimums.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}.")
        if self.n_rows is not None:
            if (
                isinstance(self.n_rows, bool)
                or not isinstance(self.n_rows, int)
                or self.n_rows < 1
            ):
                raise ValueError("n_rows must be None or a positive integer.")
        positive_floats = {
            "max_time_s": self.max_time_s,
            "check_interval_s": self.check_interval_s,
            "observation_interval_s": self.observation_interval_s,
            "rtol": self.rtol,
            "atol": self.atol,
            "concentration_relative_tolerance": (
                self.concentration_relative_tolerance
            ),
            "flux_relative_tolerance": self.flux_relative_tolerance,
            "concentration_scale_floor_nd": (
                self.concentration_scale_floor_nd
            ),
            "flux_scale_floor": self.flux_scale_floor,
            "concentration_stop_nd": self.concentration_stop_nd,
            "event_time_tolerance_s": self.event_time_tolerance_s,
        }
        for name, value in positive_floats.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if (
            not np.isfinite(self.concentration_noise_nd)
            or self.concentration_noise_nd < 0.0
        ):
            raise ValueError(
                "concentration_noise_nd must be finite and nonnegative."
            )
        if not 1e-8 < self.concentration_stop_nd < 1.0:
            raise ValueError(
                "concentration_stop_nd must exceed the numerical floor "
                "1e-8 and remain below the initial concentration 1."
            )
        if self.event_time_tolerance_s >= self.observation_interval_s:
            raise ValueError(
                "event_time_tolerance_s must be smaller than the "
                "observation interval."
            )
        for name, interval in {
            "check_interval_s": self.check_interval_s,
            "observation_interval_s": self.observation_interval_s,
        }.items():
            interval_count = self.max_time_s / interval
            if not np.isclose(
                interval_count,
                round(interval_count),
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError(
                    f"max_time_s must be an integer multiple of {name}."
                )
        if self.method not in {"BDF", "Radau"}:
            raise ValueError("method must be 'BDF' or 'Radau'.")
        if self.output_dtype not in {"float32", "float64"}:
            raise ValueError("output_dtype must be 'float32' or 'float64'.")
        if self.store_derived_fields not in {"none", "all"}:
            raise ValueError("store_derived_fields must be 'none' or 'all'.")
        for name in (
            "compressed",
            "require_all_currents_steady",
            "resume",
            "dry_run",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be Boolean.")

    @property
    def samples_dir(self) -> Path:
        return self.output_dir / "samples"

    @property
    def failed_samples_dir(self) -> Path:
        return self.output_dir / "failed_samples"

    @property
    def n_output_times(self) -> int:
        return int(round(self.max_time_s / self.observation_interval_s)) + 1

    def time_seconds(self) -> FloatArray:
        return (
            np.arange(self.n_output_times, dtype=np.float64)
            * self.observation_interval_s
        )

    def steady_state_config(self) -> SteadyStateConfig:
        return SteadyStateConfig(
            check_interval_s=self.check_interval_s,
            concentration_relative_tolerance=(
                self.concentration_relative_tolerance
            ),
            flux_relative_tolerance=self.flux_relative_tolerance,
            consecutive_checks_required=self.consecutive_checks_required,
            concentration_noise_nd=self.concentration_noise_nd,
            concentration_scale_floor_nd=(
                self.concentration_scale_floor_nd
            ),
            flux_scale_floor=self.flux_scale_floor,
            concentration_stop_nd=self.concentration_stop_nd,
            event_time_tolerance_s=self.event_time_tolerance_s,
            event_scan_substeps=self.event_scan_substeps,
            maximum_step_restarts=self.maximum_step_restarts,
        )

    def content_configuration(self) -> dict[str, object]:
        """Configuration fields that affect generated artifact contents."""

        return {
            "generator_version": GENERATOR_VERSION,
            "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
            "n_cells": self.n_cells,
            "global_seed": self.global_seed,
            "n_stratified_currents": N_STRATIFIED_CURRENTS,
            "iota_domain": [IOTA_MIN, IOTA_MAX],
            "max_time_s": self.max_time_s,
            "check_interval_s": self.check_interval_s,
            "observation_interval_s": self.observation_interval_s,
            "method": self.method,
            "rtol": self.rtol,
            "atol": self.atol,
            "concentration_relative_tolerance": (
                self.concentration_relative_tolerance
            ),
            "flux_relative_tolerance": self.flux_relative_tolerance,
            "consecutive_checks_required": (
                self.consecutive_checks_required
            ),
            "concentration_noise_nd": self.concentration_noise_nd,
            "concentration_scale_floor_nd": (
                self.concentration_scale_floor_nd
            ),
            "flux_scale_floor": self.flux_scale_floor,
            "concentration_stop_nd": self.concentration_stop_nd,
            "event_time_tolerance_s": self.event_time_tolerance_s,
            "event_scan_substeps": self.event_scan_substeps,
            "maximum_step_restarts": self.maximum_step_restarts,
            "output_dtype": self.output_dtype,
            "store_derived_fields": self.store_derived_fields,
            "compressed": self.compressed,
            "require_all_currents_steady": (
                self.require_all_currents_steady
            ),
            "mesh": "uniform",
            "advection": "centered",
            "spatial_validation_status": (
                "1160-cell production default passed 1160-to-2320 "
                "high-current doubling on row 0 and two domain-admissible "
                "streamed D/t+ extremes at 0.1% criteria; the lowest-mean-"
                "transference stress row was censored at the upper "
                "Bernstein concentration-domain boundary on both meshes"
            ),
            "initial_concentration_nd": 1.0,
            "physical_scales": asdict(PhysicalScales()),
            "rho_coefficients_01": list(FIXED_RHO_COEFFICIENTS_01),
            "rho_bounds_kg_m3": [1000.0, 2500.0],
            "concentration_property_domain_mol_m3": [0.0, 6000.0],
            "D_bounds_m2_s": [1e-12, 2e-11],
            "t_plus_bounds": [-0.25, 1.0],
            "density_derivative_scale": 1.0,
            "artificial_comsol_divide_by_6_applied": False,
            "density_dependent_velocity_factor_preserved": True,
            "observation_interpolation": (
                "accepted-step dense output; stored profiles are never "
                "linearly interpolated"
            ),
            "physical_depletion_stop_separate_from_numerical_floor": True,
            "depletion_spatial_monitor": (
                "minimum of cell averages and linearly extrapolated boundary "
                "traces"
            ),
            "voltage_model_available": False,
            "voltage_divergence_proxy": (
                "depletion flags the concentration singularity; voltage "
                "magnitude is not calculated"
            ),
        }


def _validate_coefficient(
    value: str | None,
    *,
    column: str,
    material_sample_id: int,
) -> float:
    try:
        result = float(value) if value is not None else float("nan")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"CSV row {material_sample_id} has a nonnumeric {column!r}."
        ) from exc
    if not np.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(
            f"CSV row {material_sample_id} column {column!r} must be a "
            f"finite normalized coefficient in [0, 1]; received {value!r}."
        )
    return result


def iter_transport_parameter_rows(
    csv_path: Path,
    *,
    start_row: int = 0,
    n_rows: int | None = None,
) -> Iterator[TransportParameterRow]:
    """Stream only D/t+ columns while preserving the original CSV row ID."""

    path = Path(csv_path)
    if start_row < 0:
        raise ValueError("start_row must be nonnegative.")
    if n_rows is not None and n_rows < 1:
        raise ValueError("n_rows must be None or positive.")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [
            name for name in REQUIRED_TRANSPORT_COLUMNS if name not in fieldnames
        ]
        duplicated = [
            name
            for name in REQUIRED_TRANSPORT_COLUMNS
            if fieldnames.count(name) > 1
        ]
        if duplicated:
            raise ValueError(
                f"CSV repeats required columns and is ambiguous: {duplicated}."
            )
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}.")

        yielded = 0
        for material_sample_id, values in enumerate(reader):
            if material_sample_id < start_row:
                continue
            if n_rows is not None and yielded >= n_rows:
                break
            d_coefficients = tuple(
                _validate_coefficient(
                    values.get(column),
                    column=column,
                    material_sample_id=material_sample_id,
                )
                for column in REQUIRED_D_COLUMNS
            )
            t_coefficients = tuple(
                _validate_coefficient(
                    values.get(column),
                    column=column,
                    material_sample_id=material_sample_id,
                )
                for column in REQUIRED_T_COLUMNS
            )
            yield TransportParameterRow(
                material_sample_id=material_sample_id,
                d_coefficients_01=d_coefficients,  # type: ignore[arg-type]
                t_plus_coefficients_01=t_coefficients,  # type: ignore[arg-type]
            )
            yielded += 1


def build_corrected_density() -> CubicBernsteinDensityLaw:
    """Construct the fixed physical density law without a derivative wrapper."""

    density = CubicBernsteinDensityLaw(
        coefficients_01=FIXED_RHO_COEFFICIENTS_01,
        extrapolation="raise",
    )
    if type(density) is not CubicBernsteinDensityLaw:
        raise RuntimeError("The batch density law must be the direct cubic law.")
    return density


def audit_corrected_density_derivative(
    density: CubicBernsteinDensityLaw | None = None,
    scales: PhysicalScales | None = None,
) -> dict[str, object]:
    """Fail fast unless the complete analytic density derivative is active."""

    active_density = build_corrected_density() if density is None else density
    active_scales = PhysicalScales() if scales is None else scales
    if type(active_density) is not CubicBernsteinDensityLaw:
        raise RuntimeError(
            "A derivative-scaled compatibility density is forbidden here."
        )
    anchors = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    derivatives = active_density.drho_dc(anchors, active_scales)
    expected = np.array(
        [301.014, 464.988375, 599.2965],
        dtype=np.float64,
    )
    if not np.allclose(derivatives, expected, rtol=2e-13, atol=2e-10):
        raise RuntimeError(
            "Density derivative guard failed; the coefficient order, chain "
            "rule, or COMSOL 1/6 correction is wrong."
        )

    finite_difference_step = 1e-6
    c_anchor = np.array([1.0], dtype=np.float64)
    derivative_anchor = float(derivatives[1])
    derivative_fd = float(
        (
            active_density.rho_phys(
                c_anchor + finite_difference_step,
                active_scales,
            )[0]
            - active_density.rho_phys(
                c_anchor - finite_difference_step,
                active_scales,
            )[0]
        )
        / (2.0 * finite_difference_step)
    )
    relative_error = abs(derivative_anchor - derivative_fd) / abs(
        derivative_anchor
    )
    if relative_error > 2e-9:
        raise RuntimeError(
            "Analytic density derivative failed its finite-difference audit."
        )

    rho_anchor = float(active_density.rho_phys(c_anchor, active_scales)[0])
    denominator_one = rho_anchor - derivative_anchor
    denominator_two = (
        rho_anchor
        - active_scales.salt_molar_mass_kg_mol
        * active_scales.concentration_mol_m3
    )
    alpha_anchor = denominator_one / denominator_two
    volume_anchor = (
        active_scales.salt_molar_mass_kg_mol
        * active_scales.concentration_mol_m3
        - derivative_anchor
    ) / denominator_one
    return {
        "implementation": "CubicBernsteinDensityLaw.drho_dc",
        "rho_coefficients_01": list(FIXED_RHO_COEFFICIENTS_01),
        "coefficient_order": "B_0,3(u) through B_3,3(u); not reversed",
        "density_derivative_scale": 1.0,
        "scaled_derivative_compatibility_wrapper_used": False,
        "artificial_comsol_divide_by_6_applied": False,
        "c_nd_anchors": anchors.tolist(),
        "drho_dc_nd_kg_m3": derivatives.tolist(),
        "c_nd_audit_anchor": 1.0,
        "analytic_drho_dc_nd_kg_m3": derivative_anchor,
        "finite_difference_drho_dc_nd_kg_m3": derivative_fd,
        "finite_difference_relative_error": relative_error,
        "legacy_comsol_one_sixth_value_kg_m3": derivative_anchor / 6.0,
        "correct_to_legacy_derivative_ratio": 6.0,
        "alpha_anchor": alpha_anchor,
        "V_hat_anchor": volume_anchor,
    }


def build_material_current_bank(
    row: TransportParameterRow,
    config: BatchGenerationConfig,
) -> tuple[StratifiedCurrentDesign, PreparedCurrentBatch]:
    """Prepare eight corrected-density current problems for one CSV row."""

    scales = PhysicalScales()
    density = build_corrected_density()
    transport = CubicBernsteinTransport(
        d_coefficients_01=row.d_coefficients_01,
        t_coefficients_01=row.t_plus_coefficients_01,
    )
    design = build_stratified_current_design(
        row.material_sample_id,
        n_currents=N_STRATIFIED_CURRENTS,
        iota_min=IOTA_MIN,
        iota_max=IOTA_MAX,
        global_seed=config.global_seed,
        include_lower_endpoint_control=False,
        include_upper_endpoint_control=False,
        scales=scales,
    )
    time_seconds = config.time_seconds()
    batch = prepare_constant_current_cases(
        transport,
        density,
        design.current_densities_a_m2,
        scales=scales,
        n_cells=config.n_cells,
        mesh_faces_nd=None,
        tau_eval=scales.time_to_dimensionless(time_seconds),
        initial_concentration=1.0,
        advection="centered",
    )
    prepared_iotas = np.array(
        [case.iota for case in batch.cases],
        dtype=np.float64,
    )
    expected_iotas = np.asarray(design.stratified_iotas, dtype=np.float64)
    if not np.allclose(
        prepared_iotas,
        expected_iotas,
        rtol=2e-15,
        atol=0.0,
    ):
        raise RuntimeError(
            "Dimensionless currents changed during the A/m^2 round trip."
        )
    if len(batch.cases) != N_STRATIFIED_CURRENTS:
        raise RuntimeError("A material bank must contain exactly eight cases.")
    if type(batch.density) is not CubicBernsteinDensityLaw:
        raise RuntimeError("A scaled density derivative entered the batch.")
    for case in batch.cases:
        if case.problem.transport is not transport:
            raise RuntimeError("Current cases do not share one transport law.")
        if case.problem.density is not density:
            raise RuntimeError("Current cases do not share one density law.")
        if case.problem.scales is not scales:
            raise RuntimeError("Current cases do not share physical scales.")
    return design, batch


def _sample_output_path(config: BatchGenerationConfig, sample_id: int) -> Path:
    return config.samples_dir / f"material_{sample_id:06d}.npz"


def _stable_json_fingerprint(payload: dict[str, object]) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_run_manifest(config: BatchGenerationConfig) -> dict[str, object]:
    """Build the immutable physics/storage contract for resumable artifacts."""

    stat = config.source_csv.stat()
    source = {
        "path": str(config.source_csv),
        "size_bytes": stat.st_size,
        "sha256": _file_sha256(config.source_csv),
        "required_columns": list(REQUIRED_TRANSPORT_COLUMNS),
        "explicitly_ignored_columns": [
            "rho_0..rho_3",
            "Tf_0..Tf_3",
            "kappa_0..kappa_3",
        ],
        "material_sample_id_definition": "zero-based source CSV data-row index",
    }
    density_audit = audit_corrected_density_derivative()
    content = config.content_configuration()
    implementation_files = {
        name: _file_sha256(PROJECT_ROOT / name)
        for name in (
            "batch_synthetic_generation.py",
            "electrolyte_mol.py",
            "nondimensional_bernstein_pde.py",
            "steady_state_stop.py",
            "stratified_current_sampling.py",
        )
    }
    software = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    fingerprint_payload = {
        "source_sha256": source["sha256"],
        "source_size_bytes": source["size_bytes"],
        "content_configuration": content,
        "current_sampler_version": CURRENT_SAMPLER_VERSION,
        "implementation_file_sha256": implementation_files,
        "software": software,
    }
    run_fingerprint = _stable_json_fingerprint(fingerprint_payload)
    return {
        "created_utc": _utc_now(),
        "run_fingerprint": run_fingerprint,
        "source_csv": source,
        "content_configuration": content,
        "density_derivative_audit": density_audit,
        "implementation_file_sha256": implementation_files,
        "current_sampling": {
            "sampler_version": CURRENT_SAMPLER_VERSION,
            "method": "one randomized interior draw per equal-width stratum",
            "n_currents": N_STRATIFIED_CURRENTS,
            "iota_min": IOTA_MIN,
            "iota_max": IOTA_MAX,
            "stratum_width": (
                (IOTA_MAX - IOTA_MIN) / N_STRATIFIED_CURRENTS
            ),
            "exact_endpoint_controls_included": False,
        },
        "software": software,
        "output_schema": {
            "one_file_per_material": "samples/material_XXXXXX.npz",
            "numerical_failure_attempts": (
                "failed_samples/material_XXXXXX_attempt_UUID.npz"
            ),
            "concentration_nd_axis_order": "current,time,space_cell",
            "concentration_nd_shape": [
                N_STRATIFIED_CURRENTS,
                config.n_output_times,
                config.n_cells,
            ],
            "time_axis": "uniform experimental observation grid",
            "observation_interval_s": config.observation_interval_s,
            "steady_check_interval_s": config.check_interval_s,
            "interpolation": "accepted-step BDF/Radau dense output",
            "unused_early_stop_frames": "NaN",
            "validity_array": "valid_time_mask[current,time]",
            "terminal_profile_repetition_used": False,
            "derived_field_policy": config.store_derived_fields,
            "derived_field_axis_order_when_stored": (
                "current,time,space_face"
            ),
            "training_eligibility_default": (
                "all eight currents must have status=steady; separate "
                "transient_training_eligible accepts safe truncated cases"
                if config.require_all_currents_steady
                else (
                    "steady, max_time, or concentration_limited are accepted; "
                    "invalid/failure rejected"
                )
            ),
            "depletion_event_profile": "depletion_profile_nd[current,space]",
            "voltage_model_available": False,
        },
    }


def _write_json_atomically(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def ensure_compatible_run_manifest(
    config: BatchGenerationConfig,
    proposed: dict[str, object],
) -> None:
    """Create the run contract or reject an incompatible output directory."""

    manifest_path = config.output_dir / "run_config.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != proposed.get("run_fingerprint"):
            raise RuntimeError(
                "Output directory contains artifacts from an incompatible "
                "source/configuration. Use a new output directory."
            )
        return
    _write_json_atomically(manifest_path, proposed)


def _artifact_is_complete(
    path: Path,
    *,
    run_fingerprint: str,
    material_sample_id: int,
    config: BatchGenerationConfig,
) -> bool:
    if not path.is_file():
        return False
    try:
        required_shapes: dict[str, tuple[int, ...]] = {
            "artifact_schema_version": (),
            "attempt_complete": (),
            "generation_complete": (),
            "run_fingerprint": (),
            "material_sample_id": (),
            "D_coefficients_01": (4,),
            "t_plus_coefficients_01": (4,),
            "rho_coefficients_01": (4,),
            "iota": (N_STRATIFIED_CURRENTS,),
            "current_density_a_m2": (N_STRATIFIED_CURRENTS,),
            "time_s": (config.n_output_times,),
            "x_cells_nd": (config.n_cells,),
            "x_faces_nd": (config.n_cells + 1,),
            "concentration_nd": (
                N_STRATIFIED_CURRENTS,
                config.n_output_times,
                config.n_cells,
            ),
            "valid_time_mask": (
                N_STRATIFIED_CURRENTS,
                config.n_output_times,
            ),
            "status": (N_STRATIFIED_CURRENTS,),
            "stored_time_count": (N_STRATIFIED_CURRENTS,),
            "observation_interval_s": (),
            "depletion_threshold_nd": (),
            "depletion_monitor_kind": (),
            "depletion_event_time_tolerance_s": (),
            "depletion_detected": (N_STRATIFIED_CURRENTS,),
            "depletion_time_s": (N_STRATIFIED_CURRENTS,),
            "depletion_time_lower_s": (N_STRATIFIED_CURRENTS,),
            "depletion_time_upper_s": (N_STRATIFIED_CURRENTS,),
            "depletion_cell_index": (N_STRATIFIED_CURRENTS,),
            "depletion_location_x_nd": (N_STRATIFIED_CURRENTS,),
            "depletion_concentration_nd": (N_STRATIFIED_CURRENTS,),
            "depletion_profile_nd": (
                N_STRATIFIED_CURRENTS,
                config.n_cells,
            ),
            "last_safe_observation_time_s": (N_STRATIFIED_CURRENTS,),
            "depletion_censor_time_s": (N_STRATIFIED_CURRENTS,),
            "voltage_model_available": (),
            "voltage_divergence_proxy_detected": (
                N_STRATIFIED_CURRENTS,
            ),
            "voltage_divergence_proxy_time_s": (
                N_STRATIFIED_CURRENTS,
            ),
            "voltage_status": (),
            "limiting_current_status": (),
            "limiting_current_bracket_valid": (),
            "limiting_current_lower_bound_iota": (),
            "limiting_current_upper_bound_iota": (),
            "steady_training_eligible": (),
            "transient_training_eligible": (),
            "training_eligible": (),
            "metadata_json": (),
        }
        if config.store_derived_fields == "all":
            face_shape = (
                N_STRATIFIED_CURRENTS,
                config.n_output_times,
                config.n_cells + 1,
            )
            required_shapes.update(
                {
                    "velocity_faces_nd": face_shape,
                    "q_faces_nd": face_shape,
                    "total_flux_faces_nd": face_shape,
                }
            )
        with zipfile.ZipFile(path, "r") as archive:
            names = set(archive.namelist())
            for name, expected_shape in required_shapes.items():
                member = f"{name}.npy"
                if member not in names:
                    return False
                with archive.open(member, "r") as handle:
                    version = np.lib.format.read_magic(handle)
                    if version == (1, 0):
                        shape, _, _ = np.lib.format.read_array_header_1_0(handle)
                    elif version == (2, 0):
                        shape, _, _ = np.lib.format.read_array_header_2_0(handle)
                    else:
                        return False
                if tuple(shape) != expected_shape:
                    return False
        with np.load(path, allow_pickle=False) as artifact:
            statuses = artifact["status"]
            stored_counts = artifact["stored_time_count"]
            validity_mask = artifact["valid_time_mask"]
            stored_concentration = artifact["concentration_nd"]
            iotas = artifact["iota"]
            depletion = artifact["depletion_detected"]
            depletion_time = artifact["depletion_time_s"]
            depletion_time_lower = artifact["depletion_time_lower_s"]
            depletion_time_upper = artifact["depletion_time_upper_s"]
            depletion_cells = artifact["depletion_cell_index"]
            depletion_locations = artifact["depletion_location_x_nd"]
            depletion_concentrations = artifact[
                "depletion_concentration_nd"
            ]
            depletion_profiles = artifact["depletion_profile_nd"]
            last_safe_times = artifact["last_safe_observation_time_s"]
            voltage_proxy = artifact[
                "voltage_divergence_proxy_detected"
            ]
            voltage_proxy_time = artifact[
                "voltage_divergence_proxy_time_s"
            ]
            time_s = artifact["time_s"]
            edges = np.linspace(
                IOTA_MIN,
                IOTA_MAX,
                N_STRATIFIED_CURRENTS + 1,
            )
            not_depleted = ~depletion
            finite_concentration_frames = np.all(
                np.isfinite(stored_concentration),
                axis=2,
            )
            concentration_contract = bool(
                np.array_equal(finite_concentration_frames, validity_mask)
                and np.array_equal(
                    validity_mask,
                    np.arange(config.n_output_times)[None, :]
                    < stored_counts[:, None],
                )
                and np.all(
                    np.isnan(stored_concentration[~validity_mask])
                )
                and np.all(
                    stored_concentration[validity_mask]
                    > config.concentration_stop_nd
                )
            )
            derived_contract = True
            if config.store_derived_fields == "all":
                for field_name in (
                    "velocity_faces_nd",
                    "q_faces_nd",
                    "total_flux_faces_nd",
                ):
                    field = artifact[field_name]
                    finite_frames = np.all(np.isfinite(field), axis=2)
                    derived_contract = bool(
                        derived_contract
                        and np.array_equal(finite_frames, validity_mask)
                        and np.all(np.isnan(field[~validity_mask]))
                    )
            depletion_contract = bool(
                np.all(np.isfinite(depletion_time[depletion]))
                and np.all(np.isnan(depletion_time[not_depleted]))
                and np.all(
                    depletion_time_lower[depletion]
                    <= depletion_time[depletion]
                )
                and np.all(
                    depletion_time[depletion]
                    <= depletion_time_upper[depletion]
                )
                and np.all(depletion_cells[depletion] >= 0)
                and np.all(depletion_cells[depletion] < config.n_cells)
                and np.all(depletion_cells[not_depleted] == -1)
                and np.all(
                    (depletion_locations[depletion] >= 0.0)
                    & (depletion_locations[depletion] <= 1.0)
                )
                and np.all(np.isnan(depletion_locations[not_depleted]))
                and np.all(
                    np.isfinite(depletion_concentrations[depletion])
                    & (
                        depletion_concentrations[depletion]
                        <= config.concentration_stop_nd + 1e-7
                    )
                )
                and np.all(np.isnan(depletion_concentrations[not_depleted]))
                and np.all(np.isfinite(depletion_profiles[depletion]))
                and np.all(depletion_profiles[depletion] > 0.0)
                and np.all(np.isnan(depletion_profiles[not_depleted]))
                and np.all(
                    (
                        last_safe_times[depletion]
                        < depletion_time[depletion]
                    )
                    | (
                        np.isnan(last_safe_times[depletion])
                        & (depletion_time[depletion] == 0.0)
                    )
                )
                and np.array_equal(voltage_proxy, depletion)
                and np.allclose(
                    voltage_proxy_time[depletion],
                    depletion_time[depletion],
                    rtol=0.0,
                    atol=config.event_time_tolerance_s,
                )
                and np.all(np.isnan(voltage_proxy_time[not_depleted]))
            )
            return bool(
                artifact["generation_complete"].item()
                and artifact["attempt_complete"].item()
                and artifact["run_fingerprint"].item() == run_fingerprint
                and int(artifact["material_sample_id"].item())
                == material_sample_id
                and int(artifact["artifact_schema_version"].item())
                == ARTIFACT_SCHEMA_VERSION
                and np.all(
                    np.isin(
                        statuses,
                        [
                            "steady",
                            "max_time",
                            "concentration_limited",
                            "invalid",
                        ],
                    )
                )
                and np.array_equal(
                    validity_mask.sum(axis=1),
                    stored_counts,
                )
                and concentration_contract
                and derived_contract
                and np.array_equal(
                    depletion,
                    statuses == "concentration_limited",
                )
                and depletion_contract
                and np.isclose(
                    artifact["depletion_threshold_nd"].item(),
                    config.concentration_stop_nd,
                    rtol=0.0,
                    atol=0.0,
                )
                and artifact["depletion_monitor_kind"].item()
                == DEPLETION_MONITOR_KIND
                and np.isclose(
                    artifact["observation_interval_s"].item(),
                    config.observation_interval_s,
                    rtol=0.0,
                    atol=0.0,
                )
                and np.allclose(
                    np.diff(time_s),
                    config.observation_interval_s,
                    rtol=0.0,
                    atol=2e-12,
                )
                and not bool(artifact["voltage_model_available"].item())
                and artifact["voltage_status"].item()
                == "not_evaluated_missing_voltage_law"
                and artifact["limiting_current_status"].item()
                in {
                    "bracketed",
                    "above_sampled_range",
                    "below_sampled_range",
                    "nonmonotone",
                    "censored",
                }
                and np.all(iotas > edges[:-1])
                and np.all(iotas < edges[1:])
                and np.array_equal(
                    artifact["rho_coefficients_01"],
                    np.asarray(FIXED_RHO_COEFFICIENTS_01),
                )
            )
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def _write_npz_atomically(
    path: Path,
    arrays: dict[str, object],
    *,
    compressed: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    writer = np.savez_compressed if compressed else np.savez
    try:
        with temporary.open("wb") as handle:
            writer(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _result_time_indices(
    result: SteadyStateSolveResult,
    common_time_s: FloatArray,
) -> NDArray[np.int64]:
    indices = np.rint(result.time_s / (common_time_s[1] - common_time_s[0])).astype(
        np.int64
    )
    if (
        np.any(indices < 0)
        or np.any(indices >= common_time_s.size)
        or np.unique(indices).size != indices.size
        or not np.allclose(
            common_time_s[indices],
            result.time_s,
            rtol=0.0,
            atol=2e-9,
        )
    ):
        raise RuntimeError(
            "Solver output times do not align with the common checkpoint grid."
        )
    return indices


def _final_check_value(
    result: SteadyStateSolveResult,
    attribute: str,
) -> float:
    if not result.checks:
        return float("nan")
    return float(getattr(result.checks[-1], attribute))


def assess_limiting_current(
    iotas: FloatArray,
    current_densities_a_m2: FloatArray,
    statuses: NDArray[np.str_],
) -> dict[str, object]:
    """Summarize the tested limiting current without claiming an exact value.

    ``steady`` and ``max_time`` cases are nondepleting over their simulated
    horizon; ``concentration_limited`` cases crossed the explicit depletion
    threshold. Other statuses are censored. The result is therefore a sampled
    bracket or a one-sided/censored statement, never an exact limiting current.
    """

    iota_array = np.asarray(iotas, dtype=np.float64)
    current_array = np.asarray(current_densities_a_m2, dtype=np.float64)
    status_array = np.asarray(statuses)
    if not (
        iota_array.ndim == current_array.ndim == status_array.ndim == 1
        and iota_array.size == current_array.size == status_array.size
        and iota_array.size > 0
    ):
        raise ValueError("Current-limit inputs must be equal-length vectors.")
    order = np.argsort(iota_array, kind="stable")
    ordered_iota = iota_array[order]
    ordered_current = current_array[order]
    ordered_status = status_array[order]
    safe = np.isin(ordered_status, ["steady", "max_time"])
    limited = ordered_status == "concentration_limited"
    censored = ~(safe | limited)

    safe_indices = np.flatnonzero(safe)
    limited_indices = np.flatnonzero(limited)
    lower_iota = float("nan")
    upper_iota = float("nan")
    lower_current = float("nan")
    upper_current = float("nan")
    bracket_valid = False

    if limited_indices.size == 0:
        if safe_indices.size:
            index = int(safe_indices[-1])
            lower_iota = float(ordered_iota[index])
            lower_current = float(ordered_current[index])
        status = "above_sampled_range" if np.all(safe) else "censored"
    else:
        first_limited = int(limited_indices[0])
        safe_below = safe_indices[safe_indices < first_limited]
        safe_above = safe_indices[safe_indices > first_limited]
        upper_iota = float(ordered_iota[first_limited])
        upper_current = float(ordered_current[first_limited])
        if safe_above.size:
            status = "nonmonotone"
        elif safe_below.size == 0:
            status = "censored" if np.any(censored[:first_limited]) else (
                "below_sampled_range"
            )
        else:
            last_safe = int(safe_below[-1])
            lower_iota = float(ordered_iota[last_safe])
            lower_current = float(ordered_current[last_safe])
            if np.any(censored[last_safe + 1 : first_limited]):
                status = "censored"
            else:
                status = "bracketed"
                bracket_valid = True

    highest_nonlimited_iota = (
        float(ordered_iota[safe_indices[-1]])
        if safe_indices.size
        else float("nan")
    )
    lowest_limited_iota = (
        float(ordered_iota[limited_indices[0]])
        if limited_indices.size
        else float("nan")
    )
    return {
        "limiting_current_status": status,
        "limiting_current_bracket_valid": bracket_valid,
        "limiting_current_lower_bound_iota": lower_iota,
        "limiting_current_upper_bound_iota": upper_iota,
        "limiting_current_density_lower_bound_a_m2": lower_current,
        "limiting_current_density_upper_bound_a_m2": upper_current,
        "highest_nonlimited_iota": highest_nonlimited_iota,
        "lowest_limited_iota": lowest_limited_iota,
    }


def generate_material_artifact(
    row: TransportParameterRow,
    config: BatchGenerationConfig,
    run_fingerprint: str,
) -> dict[str, object]:
    """Solve all eight currents, write one atomic artifact, and return QC."""

    output_path = _sample_output_path(config, row.material_sample_id)
    if config.resume and _artifact_is_complete(
        output_path,
        run_fingerprint=run_fingerprint,
        material_sample_id=row.material_sample_id,
        config=config,
    ):
        return {
            "created_utc": _utc_now(),
            "material_sample_id": row.material_sample_id,
            "event": "skipped_complete_resume",
            "output_path": str(output_path),
        }
    if output_path.exists():
        return {
            "created_utc": _utc_now(),
            "material_sample_id": row.material_sample_id,
            "event": "existing_artifact_conflict",
            "output_path": str(output_path),
            "message": (
                "Existing artifact is incomplete, corrupt, incompatible, or "
                "resume is disabled; it was not overwritten."
            ),
        }

    try:
        design, batch = build_material_current_bank(row, config)
    except Exception as exc:
        return {
            "created_utc": _utc_now(),
            "material_sample_id": row.material_sample_id,
            "event": "material_preparation_failed",
            "message": f"{type(exc).__name__}: {exc}",
        }

    n_current = len(batch.cases)
    common_time_s = config.time_seconds()
    output_dtype = np.dtype(config.output_dtype)
    concentration = np.full(
        (n_current, common_time_s.size, config.n_cells),
        np.nan,
        dtype=output_dtype,
    )
    valid_time_mask = np.zeros(
        (n_current, common_time_s.size),
        dtype=np.bool_,
    )
    statuses = np.full(n_current, "not_run", dtype="U24")
    messages = np.full(n_current, "", dtype="U512")
    termination_time_s = np.full(n_current, np.nan, dtype=np.float64)
    stored_time_count = np.zeros(n_current, dtype=np.int32)
    nfev = np.zeros(n_current, dtype=np.int64)
    njev = np.zeros(n_current, dtype=np.int64)
    nlu = np.zeros(n_current, dtype=np.int64)
    n_steps = np.zeros(n_current, dtype=np.int64)
    n_step_restarts = np.zeros(n_current, dtype=np.int32)
    min_concentration_nd = np.full(n_current, np.nan, dtype=np.float64)
    max_concentration_nd = np.full(n_current, np.nan, dtype=np.float64)
    max_inventory_drift_relative = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    final_relative_concentration_change = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    final_relative_flux_nonuniformity = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    final_relative_rhs_residual = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    final_right_velocity_nd = np.full(n_current, np.nan, dtype=np.float64)
    final_solvent_residual_linf = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    depletion_detected = np.zeros(n_current, dtype=np.bool_)
    depletion_time_s = np.full(n_current, np.nan, dtype=np.float64)
    depletion_time_lower_s = np.full(n_current, np.nan, dtype=np.float64)
    depletion_time_upper_s = np.full(n_current, np.nan, dtype=np.float64)
    depletion_cell_index = np.full(n_current, -1, dtype=np.int32)
    depletion_location_x_nd = np.full(n_current, np.nan, dtype=np.float64)
    depletion_concentration_nd = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    depletion_profile_nd = np.full(
        (n_current, config.n_cells),
        np.nan,
        dtype=output_dtype,
    )
    last_safe_observation_time_s = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    depletion_censor_time_s = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    voltage_divergence_proxy_detected = np.zeros(
        n_current,
        dtype=np.bool_,
    )
    voltage_divergence_proxy_time_s = np.full(
        n_current,
        np.nan,
        dtype=np.float64,
    )
    velocity_faces = None
    q_faces = None
    total_flux_faces = None
    if config.store_derived_fields == "all":
        face_shape = (
            n_current,
            common_time_s.size,
            config.n_cells + 1,
        )
        velocity_faces = np.full(face_shape, np.nan, dtype=output_dtype)
        q_faces = np.full(face_shape, np.nan, dtype=output_dtype)
        total_flux_faces = np.full(face_shape, np.nan, dtype=output_dtype)

    stop_config = config.steady_state_config()
    for current_index, case in enumerate(batch.cases):
        try:
            result = solve_until_steady(
                case.problem,
                config=stop_config,
                max_time_s=config.max_time_s,
                observation_times_s=common_time_s,
                method=config.method,
                rtol=config.rtol,
                atol=config.atol,
            )
            if result.status not in {
                "steady",
                "max_time",
                "concentration_limited",
                "invalid",
                "solver_failed",
            }:
                raise RuntimeError(
                    f"Unexpected steady solver status: {result.status!r}."
                )
            time_indices = _result_time_indices(result, common_time_s)
            profiles = np.asarray(
                result.concentration_nd.T,
                dtype=output_dtype,
            )
            if (
                profiles.shape != (time_indices.size, config.n_cells)
                or not np.all(np.isfinite(profiles))
                or np.any(profiles <= config.concentration_stop_nd)
            ):
                raise RuntimeError(
                    "Steady solver returned a malformed or depletion-unsafe "
                    "concentration array."
                )

            local_velocity_faces = None
            local_q_faces = None
            local_total_flux_faces = None
            if velocity_faces is not None:
                local_face_shape = (time_indices.size, config.n_cells + 1)
                local_velocity_faces = np.empty(
                    local_face_shape,
                    dtype=output_dtype,
                )
                local_q_faces = np.empty(local_face_shape, dtype=output_dtype)
                local_total_flux_faces = np.empty(
                    local_face_shape,
                    dtype=output_dtype,
                )
                for stored_index in range(time_indices.size):
                    stored_flux = case.problem.model.evaluate_fluxes(
                        float(result.tau[stored_index]),
                        result.concentration_nd[:, stored_index],
                    )
                    local_velocity_faces[stored_index, :] = (
                        stored_flux.velocity_faces
                    )
                    local_q_faces[stored_index, :] = stored_flux.q_faces
                    local_total_flux_faces[stored_index, :] = (
                        stored_flux.total_flux_faces
                    )

            valid_checks = [check for check in result.checks if check.valid]
            local_inventory_drift = (
                max(
                    check.inventory_drift_relative for check in valid_checks
                )
                if valid_checks
                else float("nan")
            )
            local_relative_concentration_change = _final_check_value(
                result,
                "relative_concentration_change",
            )
            local_relative_flux_nonuniformity = _final_check_value(
                result,
                "relative_flux_nonuniformity",
            )
            local_relative_rhs_residual = _final_check_value(
                result,
                "relative_rhs_residual",
            )
            if hasattr(result, "termination_concentration_nd"):
                terminal_source = result.termination_concentration_nd
            elif result.concentration_nd.shape[1]:
                terminal_source = result.concentration_nd[:, -1]
            else:
                raise RuntimeError(
                    "Solver result has neither a termination state nor a "
                    "stored observation."
                )
            result_termination_state = np.asarray(
                terminal_source,
                dtype=np.float64,
            )
            result_termination_tau = (
                float(result.termination_time_s) / batch.scales.time_s
            )
            final_flux = case.problem.model.evaluate_fluxes(
                result_termination_tau,
                result_termination_state,
            )
            local_right_velocity = float(final_flux.velocity_faces[-1])
            local_solvent_residual = float(
                np.max(np.abs(final_flux.solvent_balance_residual_cells))
            )

            # Commit a current only after its profiles, derived fields, and QC
            # have all succeeded. Exceptions leave a clean all-NaN/mask-false
            # slot instead of a partially committed trajectory.
            if local_velocity_faces is not None and (
                local_q_faces is None
                or local_total_flux_faces is None
                or q_faces is None
                or total_flux_faces is None
            ):
                raise RuntimeError("Derived-field storage was not allocated.")
            concentration[current_index, time_indices, :] = profiles
            valid_time_mask[current_index, time_indices] = True
            if local_velocity_faces is not None:
                velocity_faces[current_index, time_indices, :] = (
                    local_velocity_faces
                )
                q_faces[current_index, time_indices, :] = local_q_faces
                total_flux_faces[current_index, time_indices, :] = (
                    local_total_flux_faces
                )
            statuses[current_index] = result.status
            messages[current_index] = result.message[:512]
            termination_time_s[current_index] = result.termination_time_s
            stored_time_count[current_index] = time_indices.size
            nfev[current_index] = result.nfev
            njev[current_index] = result.njev
            nlu[current_index] = result.nlu
            n_steps[current_index] = result.n_steps
            n_step_restarts[current_index] = int(
                getattr(result, "n_step_restarts", 0)
            )
            if result.concentration_nd.size:
                observed_minimum = float(np.min(result.concentration_nd))
                observed_maximum = float(np.max(result.concentration_nd))
            else:
                observed_minimum = float("inf")
                observed_maximum = float("-inf")
            min_concentration_nd[current_index] = min(
                observed_minimum,
                float(np.min(result_termination_state)),
            )
            max_concentration_nd[current_index] = max(
                observed_maximum,
                float(np.max(result_termination_state)),
            )
            max_inventory_drift_relative[current_index] = local_inventory_drift
            final_relative_concentration_change[current_index] = (
                local_relative_concentration_change
            )
            final_relative_flux_nonuniformity[current_index] = (
                local_relative_flux_nonuniformity
            )
            final_relative_rhs_residual[current_index] = (
                local_relative_rhs_residual
            )
            final_right_velocity_nd[current_index] = local_right_velocity
            final_solvent_residual_linf[current_index] = local_solvent_residual
            last_safe_observation_time_s[current_index] = (
                float(result.time_s[-1])
                if result.time_s.size
                else float("nan")
            )
            is_depleted = result.status == "concentration_limited"
            depletion_detected[current_index] = is_depleted
            if is_depleted:
                event_time = float(result.limit_event_time_s)
                event_profile = np.asarray(
                    result.termination_concentration_nd,
                    dtype=np.float64,
                )
                if (
                    event_profile.shape != (config.n_cells,)
                    or not np.all(np.isfinite(event_profile))
                    or np.min(event_profile) <= 0.0
                ):
                    raise RuntimeError(
                        "Concentration-limit event profile is malformed."
                    )
                depletion_time_s[current_index] = event_time
                depletion_time_lower_s[current_index] = max(
                    0.0,
                    event_time - config.event_time_tolerance_s,
                )
                depletion_time_upper_s[current_index] = min(
                    config.max_time_s,
                    event_time + config.event_time_tolerance_s,
                )
                depletion_cell_index[current_index] = int(
                    result.limit_event_cell_index
                )
                depletion_location_x_nd[current_index] = float(
                    result.limit_event_x_nd
                )
                depletion_concentration_nd[current_index] = float(
                    result.limit_event_min_concentration_nd
                )
                depletion_profile_nd[current_index, :] = event_profile
                depletion_censor_time_s[current_index] = event_time
                voltage_divergence_proxy_detected[current_index] = True
                voltage_divergence_proxy_time_s[current_index] = event_time
            else:
                depletion_censor_time_s[current_index] = (
                    float(result.termination_time_s)
                    if result.status in {"steady", "max_time"}
                    else (
                        float(result.time_s[-1])
                        if result.time_s.size
                        else float("nan")
                    )
                )
        except Exception as exc:
            statuses[current_index] = "exception"
            messages[current_index] = f"{type(exc).__name__}: {exc}"[:512]

    numerically_valid = np.isin(
        statuses,
        ["steady", "max_time", "concentration_limited"],
    )
    all_steady = bool(np.all(statuses == "steady"))
    all_physically_resolved = bool(
        np.all(np.isin(statuses, ["steady", "concentration_limited"]))
    )
    steady_training_eligible = all_steady
    transient_training_eligible = bool(
        np.all(numerically_valid) and np.all(stored_time_count > 0)
    )
    training_eligible = (
        steady_training_eligible
        if config.require_all_currents_steady
        else transient_training_eligible
    )
    status_counts = {
        name: int(np.count_nonzero(statuses == name))
        for name in (
            "steady",
            "max_time",
            "concentration_limited",
            "invalid",
            "solver_failed",
            "exception",
        )
    }
    if sum(status_counts.values()) != N_STRATIFIED_CURRENTS:
        raise RuntimeError("Not every current received a terminal status.")
    if not np.array_equal(
        valid_time_mask,
        np.all(np.isfinite(concentration), axis=2),
    ):
        raise RuntimeError("Concentration values and validity mask disagree.")
    if not np.array_equal(
        valid_time_mask.sum(axis=1),
        stored_time_count,
    ):
        raise RuntimeError("Stored-time counts and validity mask disagree.")
    if velocity_faces is not None:
        for name, field in {
            "velocity": velocity_faces,
            "q": q_faces,
            "total flux": total_flux_faces,
        }.items():
            if field is None or not np.array_equal(
                valid_time_mask,
                np.all(np.isfinite(field), axis=2),
            ):
                raise RuntimeError(
                    f"{name} values and validity mask disagree."
                )

    limiting_current = assess_limiting_current(
        np.asarray(design.stratified_iotas, dtype=np.float64),
        np.asarray(design.current_densities_a_m2, dtype=np.float64),
        statuses,
    )
    limiting_current_metadata = {
        key: (
            None
            if isinstance(value, float) and not np.isfinite(value)
            else value
        )
        for key, value in limiting_current.items()
    }

    generation_complete = not bool(
        np.any(np.isin(statuses, ["solver_failed", "exception"]))
    )
    metadata = {
        "created_utc": _utc_now(),
        "generator_version": GENERATOR_VERSION,
        "run_fingerprint": run_fingerprint,
        "source": row.to_dict(),
        "density": {
            "rho_coefficients_01": list(FIXED_RHO_COEFFICIENTS_01),
            "source_csv_rho_columns_used": False,
            "density_derivative_scale": 1.0,
            "artificial_comsol_divide_by_6_applied": False,
        },
        "current_design": design.to_manifest(),
        "solver_status_counts": status_counts,
        "attempt_complete": True,
        "generation_complete": generation_complete,
        "all_currents_steady": all_steady,
        "all_currents_physically_resolved": all_physically_resolved,
        "steady_training_eligible": steady_training_eligible,
        "transient_training_eligible": transient_training_eligible,
        "training_eligible": training_eligible,
        "concentration_axis_order": "current,time,space_cell",
        "derived_field_policy": config.store_derived_fields,
        "unused_early_stop_frames": "NaN with valid_time_mask=False",
        "uniform_observation_interval_s": config.observation_interval_s,
        "observation_interpolation": "accepted-step dense output",
        "depletion": {
            "definition": "first monitored min_x(c_nd) <= concentration_stop_nd",
            "monitor_kind": DEPLETION_MONITOR_KIND,
            "spatial_monitor": (
                "cell averages plus linear extrapolation to both boundaries"
            ),
            "concentration_stop_nd": config.concentration_stop_nd,
            "event_time_tolerance_s": config.event_time_tolerance_s,
            "off_grid_event_profile_stored_separately": True,
            "negative_concentration_profiles_stored": False,
        },
        "limiting_current": limiting_current_metadata,
        "voltage": {
            "model_available": False,
            "status": "not_evaluated_missing_voltage_law",
            "divergence_proxy": (
                "concentration depletion flags the log-concentration "
                "singularity only"
            ),
        },
    }
    arrays: dict[str, object] = {
        "artifact_schema_version": np.array(
            ARTIFACT_SCHEMA_VERSION,
            dtype=np.int16,
        ),
        "attempt_complete": np.array(True, dtype=np.bool_),
        "generation_complete": np.array(
            generation_complete,
            dtype=np.bool_,
        ),
        "run_fingerprint": np.array(run_fingerprint),
        "material_sample_id": np.array(
            row.material_sample_id,
            dtype=np.int64,
        ),
        "source_line_number": np.array(row.source_line_number, dtype=np.int64),
        "D_coefficients_01": np.asarray(
            row.d_coefficients_01,
            dtype=np.float64,
        ),
        "t_plus_coefficients_01": np.asarray(
            row.t_plus_coefficients_01,
            dtype=np.float64,
        ),
        "rho_coefficients_01": np.asarray(
            FIXED_RHO_COEFFICIENTS_01,
            dtype=np.float64,
        ),
        "iota": np.asarray(design.stratified_iotas, dtype=np.float64),
        "current_density_a_m2": np.asarray(
            design.current_densities_a_m2,
            dtype=np.float64,
        ),
        "stratum_edges_iota": np.asarray(
            design.stratum_edges,
            dtype=np.float64,
        ),
        "time_s": common_time_s,
        "tau": batch.scales.time_to_dimensionless(common_time_s),
        "x_cells_nd": batch.cases[0].problem.model.x_cells,
        "x_faces_nd": batch.cases[0].problem.model.x_faces,
        "concentration_nd": concentration,
        "valid_time_mask": valid_time_mask,
        "status": statuses,
        "message": messages,
        "termination_time_s": termination_time_s,
        "stored_time_count": stored_time_count,
        "nfev": nfev,
        "njev": njev,
        "nlu": nlu,
        "n_steps": n_steps,
        "n_step_restarts": n_step_restarts,
        "min_concentration_nd": min_concentration_nd,
        "max_concentration_nd": max_concentration_nd,
        "max_inventory_drift_relative": max_inventory_drift_relative,
        "final_relative_concentration_change": (
            final_relative_concentration_change
        ),
        "final_relative_flux_nonuniformity": (
            final_relative_flux_nonuniformity
        ),
        "final_relative_rhs_residual": final_relative_rhs_residual,
        "final_right_velocity_nd": final_right_velocity_nd,
        "final_solvent_residual_linf": final_solvent_residual_linf,
        "observation_interval_s": np.array(
            config.observation_interval_s,
            dtype=np.float64,
        ),
        "depletion_threshold_nd": np.array(
            config.concentration_stop_nd,
            dtype=np.float64,
        ),
        "depletion_monitor_kind": np.array(DEPLETION_MONITOR_KIND),
        "depletion_event_time_tolerance_s": np.array(
            config.event_time_tolerance_s,
            dtype=np.float64,
        ),
        "depletion_detected": depletion_detected,
        "depletion_time_s": depletion_time_s,
        "depletion_time_lower_s": depletion_time_lower_s,
        "depletion_time_upper_s": depletion_time_upper_s,
        "depletion_cell_index": depletion_cell_index,
        "depletion_location_x_nd": depletion_location_x_nd,
        "depletion_concentration_nd": depletion_concentration_nd,
        "depletion_profile_nd": depletion_profile_nd,
        "last_safe_observation_time_s": last_safe_observation_time_s,
        "depletion_censor_time_s": depletion_censor_time_s,
        "voltage_model_available": np.array(False, dtype=np.bool_),
        "voltage_divergence_proxy_detected": (
            voltage_divergence_proxy_detected
        ),
        "voltage_divergence_proxy_time_s": (
            voltage_divergence_proxy_time_s
        ),
        "voltage_status": np.array(
            "not_evaluated_missing_voltage_law"
        ),
        "limiting_current_status": np.array(
            limiting_current["limiting_current_status"]
        ),
        "limiting_current_bracket_valid": np.array(
            limiting_current["limiting_current_bracket_valid"],
            dtype=np.bool_,
        ),
        "limiting_current_lower_bound_iota": np.array(
            limiting_current["limiting_current_lower_bound_iota"],
            dtype=np.float64,
        ),
        "limiting_current_upper_bound_iota": np.array(
            limiting_current["limiting_current_upper_bound_iota"],
            dtype=np.float64,
        ),
        "limiting_current_density_lower_bound_a_m2": np.array(
            limiting_current[
                "limiting_current_density_lower_bound_a_m2"
            ],
            dtype=np.float64,
        ),
        "limiting_current_density_upper_bound_a_m2": np.array(
            limiting_current[
                "limiting_current_density_upper_bound_a_m2"
            ],
            dtype=np.float64,
        ),
        "highest_nonlimited_iota": np.array(
            limiting_current["highest_nonlimited_iota"],
            dtype=np.float64,
        ),
        "lowest_limited_iota": np.array(
            limiting_current["lowest_limited_iota"],
            dtype=np.float64,
        ),
        "all_currents_steady": np.array(all_steady, dtype=np.bool_),
        "all_currents_physically_resolved": np.array(
            all_physically_resolved,
            dtype=np.bool_,
        ),
        "steady_training_eligible": np.array(
            steady_training_eligible,
            dtype=np.bool_,
        ),
        "transient_training_eligible": np.array(
            transient_training_eligible,
            dtype=np.bool_,
        ),
        "training_eligible": np.array(training_eligible, dtype=np.bool_),
        "metadata_json": np.array(
            json.dumps(metadata, sort_keys=True, allow_nan=False)
        ),
    }
    if velocity_faces is not None:
        arrays.update(
            {
                "velocity_faces_nd": velocity_faces,
                "q_faces_nd": q_faces,
                "total_flux_faces_nd": total_flux_faces,
            }
        )
    if generation_complete:
        artifact_path = output_path
        event_name = "generated"
    else:
        artifact_path = config.failed_samples_dir / (
            f"material_{row.material_sample_id:06d}_"
            f"attempt_{uuid.uuid4().hex}.npz"
        )
        event_name = "generated_with_numerical_failures"
    _write_npz_atomically(
        artifact_path,
        arrays,
        compressed=config.compressed,
    )
    return {
        "created_utc": _utc_now(),
        "material_sample_id": row.material_sample_id,
        "event": event_name,
        "output_path": str(artifact_path),
        "output_size_bytes": artifact_path.stat().st_size,
        "generation_complete": generation_complete,
        "status_counts": status_counts,
        "all_currents_steady": all_steady,
        "all_currents_physically_resolved": all_physically_resolved,
        "steady_training_eligible": steady_training_eligible,
        "transient_training_eligible": transient_training_eligible,
        "training_eligible": training_eligible,
        "limiting_current_status": limiting_current[
            "limiting_current_status"
        ],
    }


def _worker_entry(
    row: TransportParameterRow,
    config: BatchGenerationConfig,
    run_fingerprint: str,
) -> dict[str, object]:
    return generate_material_artifact(row, config, run_fingerprint)


def _append_event(handle, event: dict[str, object]) -> None:
    handle.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    handle.flush()


def _run_parallel(
    rows: Iterator[TransportParameterRow],
    config: BatchGenerationConfig,
    run_fingerprint: str,
) -> Iterator[dict[str, object]]:
    """Run a bounded number of material tasks without loading all CSV rows."""

    with ProcessPoolExecutor(max_workers=config.workers) as executor:
        pending = {}

        def submit_next() -> bool:
            try:
                row = next(rows)
            except StopIteration:
                return False
            future = executor.submit(_worker_entry, row, config, run_fingerprint)
            pending[future] = row.material_sample_id
            return True

        for _ in range(2 * config.workers):
            if not submit_next():
                break
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                sample_id = pending.pop(future)
                try:
                    yield future.result()
                except Exception as exc:
                    yield {
                        "created_utc": _utc_now(),
                        "material_sample_id": sample_id,
                        "event": "worker_exception",
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                submit_next()


def run_batch(config: BatchGenerationConfig) -> dict[str, object]:
    """Generate the requested streamed row range and write a run summary."""

    if not config.source_csv.is_file():
        raise FileNotFoundError(f"Source CSV not found: {config.source_csv}")
    manifest = build_run_manifest(config)
    run_fingerprint = str(manifest["run_fingerprint"])
    rows = iter_transport_parameter_rows(
        config.source_csv,
        start_row=config.start_row,
        n_rows=config.n_rows,
    )

    if config.dry_run:
        checked = 0
        for row in rows:
            design, batch = build_material_current_bank(row, config)
            print(
                f"dry-run row {row.material_sample_id}: "
                f"{len(batch.cases)} cases, iota="
                f"{np.asarray(design.stratified_iotas)}"
            )
            checked += 1
        if checked == 0:
            raise ValueError("The requested CSV row range is empty.")
        return {
            "event": "dry_run_complete",
            "rows_checked": checked,
            "run_fingerprint": run_fingerprint,
        }

    config.output_dir.mkdir(parents=True, exist_ok=True)
    ensure_compatible_run_manifest(config, manifest)
    config.samples_dir.mkdir(parents=True, exist_ok=True)
    events_path = config.output_dir / "events.jsonl"
    counts: dict[str, int] = {}
    processed = 0
    started_utc = _utc_now()

    if config.workers == 1:
        results = (
            generate_material_artifact(row, config, run_fingerprint)
            for row in rows
        )
    else:
        results = _run_parallel(rows, config, run_fingerprint)

    with events_path.open("a", encoding="utf-8", newline="\n") as events:
        for event in results:
            _append_event(events, event)
            processed += 1
            name = str(event.get("event", "unknown"))
            counts[name] = counts.get(name, 0) + 1
            print(
                f"[{processed}] material {event.get('material_sample_id')}: "
                f"{name}"
            )

    if processed == 0:
        raise ValueError("The requested CSV row range is empty.")
    summary = {
        "started_utc": started_utc,
        "finished_utc": _utc_now(),
        "run_fingerprint": run_fingerprint,
        "requested_start_row": config.start_row,
        "requested_n_rows": config.n_rows,
        "workers": config.workers,
        "processed_materials": processed,
        "event_counts": counts,
        "events_path": str(events_path),
        "samples_dir": str(config.samples_dir),
    }
    _write_json_atomically(config.output_dir / "last_run_summary.json", summary)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start-row", type=int, default=0)
    row_group = parser.add_mutually_exclusive_group()
    row_group.add_argument(
        "--n-rows",
        type=int,
        help="Number of CSV rows to generate (default: 1 for safety).",
    )
    row_group.add_argument(
        "--all-rows",
        action="store_true",
        help="Process every CSV row from --start-row onward.",
    )
    parser.add_argument("--n-cells", type=int, default=DEFAULT_N_CELLS)
    parser.add_argument("--global-seed", type=int, default=DEFAULT_GLOBAL_SEED)
    parser.add_argument(
        "--max-time-s",
        type=float,
        default=DEFAULT_MAX_TIME_S,
        help="Maximum physical time per current in seconds (default: 36000 = 10 h).",
    )
    parser.add_argument(
        "--check-interval-s",
        type=float,
        default=DEFAULT_CHECK_INTERVAL_S,
        help="Fixed cadence used only for steady-state decisions.",
    )
    parser.add_argument(
        "--observation-interval-s",
        type=float,
        default=DEFAULT_OBSERVATION_INTERVAL_S,
        help=(
            "Uniform experimental measurement cadence; profiles are sampled "
            "from the integrator's dense output."
        ),
    )
    parser.add_argument(
        "--concentration-stop-nd",
        type=float,
        default=DEFAULT_CONCENTRATION_STOP_ND,
        help=(
            "Stop a current as concentration-limited when min(c_nd) reaches "
            "this positive threshold."
        ),
    )
    parser.add_argument(
        "--event-time-tolerance-s",
        type=float,
        default=DEFAULT_EVENT_TIME_TOLERANCE_S,
    )
    parser.add_argument(
        "--event-scan-substeps",
        type=int,
        default=DEFAULT_EVENT_SCAN_SUBSTEPS,
    )
    parser.add_argument(
        "--maximum-step-restarts",
        type=int,
        default=DEFAULT_MAXIMUM_STEP_RESTARTS,
    )
    parser.add_argument("--method", choices=("BDF", "Radau"), default="BDF")
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--output-dtype",
        choices=("float32", "float64"),
        default="float32",
    )
    parser.add_argument(
        "--store-derived-fields",
        choices=("none", "all"),
        default="none",
        help=(
            "Optionally store full velocity, q, and total-flux face fields; "
            "'none' keeps the concentration dataset compact."
        ),
    )
    parser.add_argument(
        "--compressed",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--allow-max-time-training",
        action="store_true",
        help=(
            "Mark a material training-eligible when all eight currents are "
            "numerically valid even if some do not reach steady state."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate rows and prepare current banks without integrating/writing.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    n_rows = None if args.all_rows else (1 if args.n_rows is None else args.n_rows)
    config = BatchGenerationConfig(
        source_csv=args.source_csv,
        output_dir=args.output_dir,
        start_row=args.start_row,
        n_rows=n_rows,
        n_cells=args.n_cells,
        global_seed=args.global_seed,
        max_time_s=args.max_time_s,
        check_interval_s=args.check_interval_s,
        observation_interval_s=args.observation_interval_s,
        concentration_stop_nd=args.concentration_stop_nd,
        event_time_tolerance_s=args.event_time_tolerance_s,
        event_scan_substeps=args.event_scan_substeps,
        maximum_step_restarts=args.maximum_step_restarts,
        method=args.method,
        rtol=args.rtol,
        atol=args.atol,
        output_dtype=args.output_dtype,
        store_derived_fields=args.store_derived_fields,
        compressed=args.compressed,
        require_all_currents_steady=not args.allow_max_time_training,
        resume=args.resume,
        workers=args.workers,
        dry_run=args.dry_run,
    )
    summary = run_batch(config)
    print(json.dumps(summary, indent=2, sort_keys=True))


__all__ = [
    "BatchGenerationConfig",
    "FIXED_RHO_COEFFICIENTS_01",
    "TransportParameterRow",
    "assess_limiting_current",
    "audit_corrected_density_derivative",
    "build_corrected_density",
    "build_material_current_bank",
    "build_run_manifest",
    "generate_material_artifact",
    "iter_transport_parameter_rows",
    "run_batch",
]


if __name__ == "__main__":
    main()

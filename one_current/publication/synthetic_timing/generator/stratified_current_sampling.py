"""Reproducible stratified sampling of dimensionless current.

Each material-property realization receives its own one-dimensional randomized
Latin-hypercube design: one current is drawn from every equal-width stratum.
The material sample ID participates in a namespaced random seed, so current
banks vary between D/t+ samples without depending on generation order.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from electrolyte_mol import PhysicalScales


FloatArray = NDArray[np.float64]
DEFAULT_N_CURRENTS = 8
DEFAULT_IOTA_MIN = 0.0
DEFAULT_IOTA_MAX = 5.0
DEFAULT_GLOBAL_SEED = 242
CURRENT_SAMPLER_NAMESPACE = 0x43555252
CURRENT_SAMPLER_VERSION = "stratified-current-v1"


def _validated_nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a nonnegative integer.")
    result = int(value)
    if result < 0 or result > np.iinfo(np.uint32).max:
        raise ValueError(f"{name} must be between 0 and 2^32-1.")
    return result


def _validated_sampling_inputs(
    *,
    material_sample_id: int,
    n_currents: int,
    iota_min: float,
    iota_max: float,
    global_seed: int,
) -> tuple[int, int, float, float, int]:
    sample_id = _validated_nonnegative_integer(
        material_sample_id,
        "material_sample_id",
    )
    seed = _validated_nonnegative_integer(global_seed, "global_seed")
    if isinstance(n_currents, bool) or not isinstance(n_currents, Integral):
        raise ValueError("n_currents must be an integer of at least 3.")
    count = int(n_currents)
    if count < 3:
        raise ValueError("n_currents must be at least 3 to form a triplet.")
    lower = float(iota_min)
    upper = float(iota_max)
    if not (
        np.isfinite(lower)
        and np.isfinite(upper)
        and upper > lower
    ):
        raise ValueError("iota bounds must be finite and strictly increasing.")
    return sample_id, count, lower, upper, seed


def sample_stratified_iotas(
    material_sample_id: int,
    *,
    n_currents: int = DEFAULT_N_CURRENTS,
    iota_min: float = DEFAULT_IOTA_MIN,
    iota_max: float = DEFAULT_IOTA_MAX,
    global_seed: int = DEFAULT_GLOBAL_SEED,
) -> FloatArray:
    """Draw one ordered, strictly interior current from every stratum."""

    sample_id, count, lower, upper, seed = _validated_sampling_inputs(
        material_sample_id=material_sample_id,
        n_currents=n_currents,
        iota_min=iota_min,
        iota_max=iota_max,
        global_seed=global_seed,
    )
    edges = np.linspace(lower, upper, count + 1, dtype=np.float64)
    seed_sequence = np.random.SeedSequence(
        [seed, sample_id, CURRENT_SAMPLER_NAMESPACE]
    )
    generator = np.random.Generator(np.random.PCG64(seed_sequence))
    unit_jitter = generator.random(count, dtype=np.float64)
    samples = edges[:-1] + unit_jitter * np.diff(edges)

    # Keep draws strictly inside each stratum even if the RNG returns zero.
    # Exact endpoints, when requested, are appended later as separate controls.
    open_lower = np.nextafter(edges[:-1], edges[1:])
    open_upper = np.nextafter(edges[1:], edges[:-1])
    if np.any(open_lower >= open_upper):
        raise ValueError("The requested strata are too narrow for float64.")
    return np.minimum(np.maximum(samples, open_lower), open_upper)


@dataclass(frozen=True)
class StratifiedCurrentDesign:
    """Dimensionless and dimensional representations of one current bank."""

    material_sample_id: int
    global_seed: int
    iota_min: float
    iota_max: float
    stratum_edges: tuple[float, ...]
    stratified_iotas: tuple[float, ...]
    control_iotas: tuple[float, ...]
    current_density_scale_a_m2: float
    include_lower_endpoint_control: bool
    include_upper_endpoint_control: bool

    @property
    def n_currents(self) -> int:
        """Number of informative stratified currents, excluding controls."""

        return len(self.stratified_iotas)

    @property
    def n_prepared_cases(self) -> int:
        return self.n_currents + len(self.control_iotas)

    @property
    def iotas(self) -> tuple[float, ...]:
        """All prepared currents: stratified draws followed by controls."""

        return self.stratified_iotas + self.control_iotas

    @property
    def current_densities_a_m2(self) -> tuple[float, ...]:
        return tuple(
            iota * self.current_density_scale_a_m2 for iota in self.iotas
        )

    def to_manifest(self) -> dict[str, object]:
        strata: list[dict[str, object]] = []
        for index, iota in enumerate(self.stratified_iotas):
            strata.append(
                {
                    "stratum_index": index,
                    "lower_iota": self.stratum_edges[index],
                    "upper_iota": self.stratum_edges[index + 1],
                    "sampled_iota": iota,
                    "current_density_a_m2": (
                        iota * self.current_density_scale_a_m2
                    ),
                    "role": "informative_stratified_candidate",
                }
            )

        controls: list[dict[str, object]] = []
        if self.include_lower_endpoint_control:
            controls.append(
                {
                    "endpoint": "lower",
                    "iota": self.iota_min,
                    "current_density_a_m2": (
                        self.iota_min * self.current_density_scale_a_m2
                    ),
                    "role": (
                        "zero_current_control"
                        if self.iota_min == 0.0
                        else "lower_boundary_control"
                    ),
                    "included_in_normal_triplets": False,
                }
            )
        if self.include_upper_endpoint_control:
            controls.append(
                {
                    "endpoint": "upper",
                    "iota": self.iota_max,
                    "current_density_a_m2": (
                        self.iota_max * self.current_density_scale_a_m2
                    ),
                    "role": "upper_boundary_control",
                    "included_in_normal_triplets": False,
                }
            )

        stratified_currents = [
            value * self.current_density_scale_a_m2
            for value in self.stratified_iotas
        ]
        return {
            "method": (
                "randomized_equal-width_stratified_sampling_"
                "equivalent_to_1d_latin_hypercube"
            ),
            "sampler_version": CURRENT_SAMPLER_VERSION,
            "rng_namespace_uint32": CURRENT_SAMPLER_NAMESPACE,
            "material_sample_id": self.material_sample_id,
            "global_seed": self.global_seed,
            "bit_generator": "PCG64",
            "ordered_by_stratum": True,
            "training_loader_must_permute_profile_current_pairs": True,
            "n_currents": self.n_currents,
            "n_stratified_currents": self.n_currents,
            "n_endpoint_controls": len(self.control_iotas),
            "n_prepared_cases": self.n_prepared_cases,
            "iota_domain": [self.iota_min, self.iota_max],
            "stratum_width": (
                (self.iota_max - self.iota_min) / self.n_currents
            ),
            "include_lower_endpoint_control": (
                self.include_lower_endpoint_control
            ),
            "include_upper_endpoint_control": (
                self.include_upper_endpoint_control
            ),
            "exact_zero_control_included": bool(0.0 in self.control_iotas),
            "controls_excluded_from_normal_triplets": True,
            "current_density_scale_a_m2": self.current_density_scale_a_m2,
            "stratum_edges": list(self.stratum_edges),
            "sampled_iotas": list(self.stratified_iotas),
            "sampled_current_densities_a_m2": stratified_currents,
            "prepared_iotas": list(self.iotas),
            "prepared_current_densities_a_m2": list(
                self.current_densities_a_m2
            ),
            "strata": strata,
            "endpoint_controls": controls,
            "ordinary_triplet_limitation": (
                "One-per-stratum sampling suppresses near-equal-current "
                "triplets; generate the designated stress-triplet fraction "
                "with a separate close-current sampler."
            ),
        }


def build_stratified_current_design(
    material_sample_id: int,
    *,
    n_currents: int = DEFAULT_N_CURRENTS,
    iota_min: float = DEFAULT_IOTA_MIN,
    iota_max: float = DEFAULT_IOTA_MAX,
    global_seed: int = DEFAULT_GLOBAL_SEED,
    include_lower_endpoint_control: bool = False,
    include_upper_endpoint_control: bool = False,
    scales: PhysicalScales | None = None,
) -> StratifiedCurrentDesign:
    """Build a reproducible current bank and optional separate controls."""

    sample_id, count, lower, upper, seed = _validated_sampling_inputs(
        material_sample_id=material_sample_id,
        n_currents=n_currents,
        iota_min=iota_min,
        iota_max=iota_max,
        global_seed=global_seed,
    )
    if not isinstance(include_lower_endpoint_control, bool):
        raise ValueError("include_lower_endpoint_control must be Boolean.")
    if not isinstance(include_upper_endpoint_control, bool):
        raise ValueError("include_upper_endpoint_control must be Boolean.")

    active_scales = PhysicalScales() if scales is None else scales
    stratified_iotas = sample_stratified_iotas(
        sample_id,
        n_currents=count,
        iota_min=lower,
        iota_max=upper,
        global_seed=seed,
    )
    controls: list[float] = []
    if include_lower_endpoint_control:
        controls.append(lower)
    if include_upper_endpoint_control:
        controls.append(upper)
    edges = np.linspace(lower, upper, count + 1, dtype=np.float64)
    return StratifiedCurrentDesign(
        material_sample_id=sample_id,
        global_seed=seed,
        iota_min=lower,
        iota_max=upper,
        stratum_edges=tuple(float(value) for value in edges),
        stratified_iotas=tuple(float(value) for value in stratified_iotas),
        control_iotas=tuple(controls),
        current_density_scale_a_m2=active_scales.current_density_a_m2,
        include_lower_endpoint_control=include_lower_endpoint_control,
        include_upper_endpoint_control=include_upper_endpoint_control,
    )


__all__ = [
    "CURRENT_SAMPLER_NAMESPACE",
    "CURRENT_SAMPLER_VERSION",
    "DEFAULT_GLOBAL_SEED",
    "DEFAULT_IOTA_MAX",
    "DEFAULT_IOTA_MIN",
    "DEFAULT_N_CURRENTS",
    "StratifiedCurrentDesign",
    "build_stratified_current_design",
    "sample_stratified_iotas",
]

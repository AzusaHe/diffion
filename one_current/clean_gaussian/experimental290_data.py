"""Prepare independent single-current operando trajectories and transport reference points."""
import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import interp1d


HERE = Path(__file__).resolve().parent
C_REF_M = 3.0
D_REF = 1e-11
FARADAY = 96485.33212
NX, NT = 290, 151
# Nominal r, layer thickness [cm], electrode area [cm²], current [µA],
# orientation and divergence are from the operando deck and profile polarity.
CASES = (
    ("B", 3, 0.20, 0.0596, 0.0724, 21.3, True, False),
    ("B", 6, 0.20, 0.0596, 0.0724, -85.3, False, True),
    ("A", 3, 0.14, 0.0552, 0.0732, 32.32, True, True),
    ("A", 9, 0.14, 0.0552, 0.0732, -58.6, False, True),
    ("G", 3, 0.08, 0.0657, 0.06117, -58.6, True, True),
)


def source_path(root, pattern):
    paths = list(root.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one {pattern} under {root}, found {paths}")
    return paths[0]


def read_rows(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=None))


def conservative_bins(x, c):
    """Integrate the linear reconstruction in each bin, holding edges constant."""
    support = np.r_[0.0, x, 1.0]
    values = np.column_stack([c[:, 0], c, c[:, -1]])
    dx = np.diff(support)
    integral = np.column_stack([np.zeros(len(c)), np.cumsum(dx * (values[:, :-1] + values[:, 1:]) / 2, axis=1)])
    edges = np.linspace(0., 1., NX + 1)
    idx = np.minimum(np.searchsorted(support, edges, side="right") - 1, len(dx) - 1)
    local = edges - support[idx]
    at_edges = integral[:, idx] + values[:, idx] * local + np.diff(values, axis=1)[:, idx] * local**2 / (2*dx[idx])
    field = NX * np.diff(at_edges, axis=1)
    np.testing.assert_allclose(field.mean(axis=1), integral[:, -1], rtol=1e-11)
    return field


def prepare_case(archive, output, design):
    cell, step, r_bulk, length_cm, area_cm2, current_uA, reflect, diverged = design
    name, = [p for p in archive.namelist() if p.endswith(f"/cell{cell}_{step}_CPdata.csv")]
    data = archive.read(name)
    case = f"cell_{cell.lower()}_cp{step}"
    scans = defaultdict(list)
    for row in read_rows(data):
        if float(row["slice"]) != 0.5:
            raise ValueError(f"Unexpected slice in {name}")
        scans[int(row["loop"])].append((float(row["x"]), float(row["c"]), float(row["t"]), row["timestamp"]))
    ordered = [sorted(scans[i]) for i in sorted(scans)]
    x_raw = np.array([point[0] for point in ordered[0]])
    c_raw = np.array([[point[1] for point in scan] for scan in ordered])
    time = np.array([scan[0][2] for scan in ordered])
    stamps = [scan[0][3] for scan in ordered]
    for scan in ordered:
        np.testing.assert_allclose([p[0] for p in scan], x_raw, rtol=0, atol=1e-12)
        if len({p[2:] for p in scan}) != 1:
            raise ValueError(f"Ambiguous time for {name}")
    if not (len(time) <= NT and np.all(np.diff(time) > 0) and np.isfinite(c_raw).all()):
        raise ValueError(f"Invalid measured trajectory {name}")
    # The authors advise trimming flat/unphysical edges. One fixed window for all cells.
    keep = (x_raw >= 0.05) & (x_raw <= 0.95)
    x, c = x_raw[keep], c_raw[:, keep] / C_REF_M
    if reflect:
        x, c = 1. - x[::-1], c[:, ::-1]
    if c[-1, :10].mean() <= c[-1, -10:].mean():
        raise ValueError(f"Expected salt enrichment at model x=0 for {case}")
    length_m = length_cm / 100.
    time_scale = length_m**2 / D_REF
    signed_j = current_uA * 1e-3 / area_cm2  # µA/cm² → mA/cm²
    iota = abs(signed_j) * 10. * length_m / (FARADAY * D_REF * C_REF_M * 1000)
    elapsed = time - time[0]
    binned = conservative_bins(x, c)
    concentration = np.full((1, NT, NX), np.nan)
    concentration[0, :len(time)] = binned
    t_s = np.full((1, NT), np.nan)
    t_s[0, :len(time)] = elapsed
    mask = np.isfinite(t_s)
    np.savez_compressed(output / f"{case}.npz", case_id=case, x_nd=(np.arange(NX)+0.5)/NX,
                        concentration=concentration, mask=mask, tau=t_s/time_scale, t_s=t_s, iota=[iota],
                        current_indices=[step], c_initial=binned[0], native_x_nd=x, native_c_nd=c,
                        native_t_s=elapsed, native_tau=elapsed/time_scale, native_cp_t_s=time,
                        timestamps=np.array(stamps), loops=np.array(sorted(scans), dtype=int),
                        physical_j_mA_cm2=signed_j, length_m=length_m)
    return dict(case_id=case, cell=cell, step=step, nominal_r=r_bulk, source=name,
                source_sha256=hashlib.sha256(data).hexdigest(), actual_frames=len(time),
                source_spatial_positions=len(x_raw), retained_spatial_positions=len(x), x_reflected=reflect,
                retained_model_x=[float(x.min()), float(x.max())],
                signed_current_uA=current_uA, signed_current_density_mA_cm2=signed_j, model_iota=iota,
                length_m=length_m, area_cm2=area_cm2, time_scale_s=time_scale,
                cp_first_last_s=time[[0,-1]].tolist(), first_last_timestamp=[stamps[0], stamps[-1]],
                initial_field_mean_M=float(binned[0].mean()*C_REF_M),
                observed_c_M=[float(c.min()*C_REF_M), float(c.max()*C_REF_M)],
                observed_c_nd=[float(c.min()),float(c.max())], voltage_diverged=diverged,
                impedance_quality="within 10% of expected" if cell=="B" else "abnormally small or changing")


def write_reference(archive, output):
    density = list(read_rows(archive.read("PEOLiTFSI transport properties/PEOdensity.csv")))
    rho = interp1d([float(p["r"]) for p in density], [float(p["rho"]) for p in density], kind="cubic")
    with (output / "reference_points.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("property", "r", "c_M", "c_nd", "value", "reported_error", "unit"))
        for key, filename, col, error, unit, scale in (
                ("D", "PEO275_D.csv", "D", "D_err", "m2/s", 1e-4),
                ("t_plus", "PEO275_transference.csv", "transference", "transference_err", "dimensionless", 1.)):
            for row in read_rows(archive.read("PEOLiTFSI transport properties/" + filename)):
                r = float(row["r"])
                c = 1000*r*float(rho(r))/(44.05 + 287.09*r)
                writer.writerow((key, r, c, c/C_REF_M, float(row[col])*scale, float(row[error])*scale, unit))


def prepare(source, output):
    output.mkdir(parents=True, exist_ok=True)
    operando = source_path(source, "Operando data*.zip")
    properties = source_path(source, "PEOLiTFSI transport properties*.zip")
    with ZipFile(operando) as archive:
        cases = [prepare_case(archive, output, design) for design in CASES]
    with ZipFile(properties) as archive:
        write_reference(archive, output)
    manifest = dict(cases=cases, source_archives=[operando.name, properties.name],
                    materials="275 kDa PEO with LiTFSI; centerline scans, 40% LiIn alloy electrodes, 90 °C operando.",
                    quality="Cell B is the published dataset. A and G showed anomalous impedance. Only B CP3 was rated non-divergent in the supplied slides.",
                    frames="Original CP scans only. First scan defines time zero and the measured starting field. Missing trailing frames are masked. No temporal interpolation or synthetic current triplets.",
                    spatial="Keep published centerline pixel samples with 0.05 ≤ x/L ≤ 0.95. Construct 290 bin means by integrating linear interpolation between samples and constant extension outside retained support. Score measured data at retained pixels after the initialization scan.",
                    polarity="Training currents are positive. Use the physical current magnitude and orient the observed salt-rich end at model x=0; the original current sign and coordinate reflection are retained for each trajectory.",
                    units="c_nd = c_M/3; tau = elapsed_s × 1e-11/L_cell²; iota = |j_A/m²| × L_cell/(96485.33212 × 1e-11 × 3000).",
                    reference="Independent supplied PEO275 reference points, not true properties for individual cells. CSV uncertainties have unspecified confidence level and reference measurement temperature is not separately documented. fits.ipynb identifies t_plus as t₊⁰ and D as cm²/s. Its conversion to M uses 1000 r × cubic-interpolated density/(44.05+287.09r). D and its reported error are converted to m²/s. Identical reference values at r=0.30, 0.40 and 0.50 appear in the source CSVs.",
                    synchrotron="All 31,006 velocity/concentration records overlap Cell B OCV step 4 by scan, position and timestamp. The separate CP and OCV electrochemical files contain potential, not a second measured concentration trajectory.")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parents[2])
    parser.add_argument("--output", type=Path, default=HERE / "experimental290_inputs")
    args = parser.parse_args()
    for info in prepare(args.source, args.output):
        print(info["case_id"], info["actual_frames"], info["retained_spatial_positions"], info["model_iota"])

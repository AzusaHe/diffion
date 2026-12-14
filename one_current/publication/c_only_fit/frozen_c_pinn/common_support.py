"""Compare 1 and 3 currents on the intersection of the two observed concentration ranges."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
METRICS = ('D_rel_L2_pct', 't_RMSE', 't_rel_L2_pct', 'theta_RMSE', 'theta_D_RMSE', 'theta_t_RMSE')


def power_curve(controls, z):
    a, b, c, d = controls
    return np.polynomial.polynomial.polyval(z, (a, 3*(b-a), 3*(a-2*b+c), d-3*c+3*b-a))


def metrics(estimated, truth, lo, hi):
    z = np.linspace(max(0, lo), min(2, hi), 301)/2
    d, dt = [1e-12 * np.exp(np.log(20) * power_curve(q[:4], z)) for q in (estimated, truth)]
    t, tt = [1.25 * power_curve(q[4:], z) - .25 for q in (estimated, truth)]
    err = estimated - truth
    return dict(zip(METRICS, (100 * np.linalg.norm(d-dt) / np.linalg.norm(dt),
                              np.linalg.norm(t-tt) / np.sqrt(len(z)),
                              100 * np.linalg.norm(t-tt) / np.linalg.norm(tt),
                              np.linalg.norm(err) / np.sqrt(8), np.linalg.norm(err[:4]) / 2,
                              np.linalg.norm(err[4:]) / 2)))


def lookup(filename):
    with (HERE / filename).open(encoding='utf-8-sig', newline='') as f:
        return {(int(r['material_id']), int(r['currents']), r['start'], r['stage']):r for r in csv.DictReader(f)}


def write(filename, rows):
    with (HERE / filename).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    observations = lookup('measurements.csv')
    canonical = lookup('material_scores.csv')
    assert len(observations) == len(canonical) == 96
    provenance = json.loads((HERE/'starts_provenance.json').read_text(encoding='utf-8'))
    with np.load(HERE/'starts.npz') as f:
        ids, selections = f['ids'], f['current_indices']
    comparisons = []
    for mid, chosen in zip(ids.tolist(), selections):
        record = provenance['source_files'][str(mid)]
        source = PROJECT / record['path']
        assert hashlib.sha256(source.read_bytes()).hexdigest() == record['sha256']
        with np.load(source) as f:
            assert f['material_sample_id'] == mid
            truth = np.r_[f['D_coefficients_01'], f['t_plus_coefficients_01']]
            bounds = {}
            for k in (1, 3):
                mask = f['valid_time_mask'][chosen[:k]]
                y = f['concentration_nd'][chosen[:k]][mask]
                assert np.isfinite(y).all()
                bounds[k] = float(y.min()), float(y.max())
        lo = max(0., bounds[1][0], bounds[3][0])
        hi = min(2., bounds[1][1], bounds[3][1])
        assert lo < hi
        for start in ('center', 'fno'):
            for stage in ('initial', 'Adam', 'L-BFGS'):
                result = dict(material_id=mid, start=start, stage=stage,
                              one_lo_nd=bounds[1][0], one_hi_nd=bounds[1][1],
                              three_lo_nd=bounds[3][0], three_hi_nd=bounds[3][1],
                              common_lo_nd=lo, common_hi_nd=hi, evaluation_points=301,
                              source=record['path'], source_sha256=record['sha256'])
                for k in (1, 3):
                    key = mid, k, start, stage
                    raw = observations[key]
                    theta = np.array([float(raw[f'theta_{j}']) for j in range(8)])
                    own = metrics(theta, truth, *bounds[k])
                    expected = canonical[key]
                    np.testing.assert_allclose([own[m] for m in METRICS], [float(expected[m]) for m in METRICS], rtol=1e-9, atol=1e-10)
                    np.testing.assert_allclose([float(expected['lo']),float(expected['hi'])], bounds[k], rtol=0, atol=1e-9)
                    result.update({f'{m}_{k}current':v for m,v in metrics(theta, truth, lo, hi).items()})
                for m in METRICS:
                    result[m+'_delta_3_minus_1'] = result[m+'_3current']-result[m+'_1current']
                comparisons.append(result)
    summary = []
    for start in ('center', 'fno'):
        for stage in ('initial', 'Adam', 'L-BFGS'):
            subset = [r for r in comparisons if (r['start'],r['stage']) == (start,stage)]
            for m in METRICS:
                delta = [r[m+'_delta_3_minus_1'] for r in subset]
                summary.append(dict(start=start, stage=stage, metric=m, materials=len(subset),
                    median_1=np.median([r[m+'_1current'] for r in subset]),
                    median_3=np.median([r[m+'_3current'] for r in subset]),
                    median_paired_delta_3_minus_1=np.median(delta), three_lower=sum(v < -1e-10 for v in delta),
                    ties=sum(abs(v) <= 1e-10 for v in delta)))
    write('common_support.csv', comparisons)
    write('common_support_summary.csv', summary)
    print(f'Verified {len(observations)} own-range results and scored {len(comparisons)} matched comparisons')


if __name__ == '__main__':
    main()

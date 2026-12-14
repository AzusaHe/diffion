"""Replay saved inversion endpoints on CPU, independently of the GPU training driver."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from fit import digest, engine, load_observations, native
from one_current.clean_gaussian.pinn_benchmark import statistics


@torch.no_grad()
def audit(mid, k, source, checkpoint, theta_truth, theta_start, params, clean, mask):
    net = torch.load(checkpoint, map_location="cpu", weights_only=True)
    frozen = torch.load(source, map_location="cpu", weights_only=True)
    assert net['settings']['field_sha256'] == digest(source)
    assert net['settings']['source_sha256'] == frozen['settings']['source_sha256']
    np.testing.assert_array_equal(net['settings']['theta0'], theta_start)
    calc = engine.Losses('cv', torch.float32, 'cpu', obs=engine.ObsGrid(np.arange(clean.shape[1]), 290, 2))
    calc.use_vdata = True
    points = torch.stack([torch.quasirandom.SobolEngine(2, scramble=True, seed=27641+10*mid+j).draw(2048) for j in range(k)])
    x = points[:, :, 0]
    t = params['end_times'][:, None] * (params['s_lo']+(1-params['s_lo'])*points[:, :, 1]).square()
    truth = torch.tensor(theta_truth, dtype=torch.float32).logit()
    row = net['rows'][-1]
    assert row['stage'] == 'L-BFGS'
    endpoint = net['stages'][row['stage']]
    init = net['stages']['initial']
    np.testing.assert_allclose(init['phi'].sigmoid(), theta_start, atol=1e-7, rtol=0)
    coeffs = endpoint['phi'].sigmoid().numpy()
    np.testing.assert_allclose(coeffs, [row[f'theta_{j}'] for j in range(8)], atol=1e-7, rtol=0)
    field = dict(c=frozen['weights'], v=endpoint['v'], phi=endpoint['phi'])
    predicted = calc.c_observations(field, params).numpy()[mask]
    clean_rmse = 3000*np.sqrt(np.mean((predicted-clean[mask])**2))
    np.testing.assert_allclose(clean_rmse, row['c_rmse_clean_mM'], atol=.002, rtol=0)
    total, terms = calc.loss_cv(field, params, x, t)
    _, truth_terms = calc.loss_cv(dict(field, phi=truth), params, x, t)
    actual = dict(**terms, objective=total, **{'truth_'+s: truth_terms[s] for s in ('pde', 'vol', 'bc')})
    for name, value in actual.items():
        np.testing.assert_allclose(float(value), row[name], atol=2e-4, rtol=.001, err_msg=f'{checkpoint.name}: {name}')
    return dict(material_id=mid, currents=k, start=row['start'], checkpoint_sha256=digest(checkpoint),
                clean_rmse_diff_mM=float(clean_rmse-row['c_rmse_clean_mM']),
                max_relative_loss_difference=max(abs(float(v)-row[n])/max(abs(row[n]), 1e-10) for n, v in actual.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true', help='Audit available cases without updating the final audit.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = []
    with np.load(native.INDEX) as idx, np.load(OUT/'starts.npz') as starts:
        selected = np.flatnonzero(idx['split']=='val')[:8]
        np.testing.assert_array_equal(idx['ids'][selected], starts['ids'])
        for n, i in enumerate(selected):
            mid = int(idx['ids'][i])
            if args.partial and not list((OUT/'cases').glob(f'material_{mid:06d}_*current_*.pt')):
                continue
            values, (valid, tau, ions), _ = load_observations(mid, idx['chosen'][i], idx['iota'][i])
            for k in (1, 3):
                source = OUT.parent/'lbfgs_continuation'/'cases'/f'material_{mid:06d}_{k}current.pt'
                nt = int(valid[:k].sum(axis=1).max())
                mask = valid[:k, :nt]
                stats = statistics(values['gaussian_noisy'][:k, :nt], ions[:k], np.tile(tau[:nt], (k, 1)))
                state = {name:torch.tensor(v, dtype=torch.bool if name in ('mask','vmask') else torch.float32) for name, v in stats.items()}
                for label, initial in [('center', np.full(8, 0.5)), ('fno', starts[f'theta{k}'][n])]:
                    checkpoint = OUT/'cases'/f'material_{mid:06d}_{k}current_{label}.pt'
                    if not checkpoint.exists() and args.partial:
                        continue
                    result = audit(mid, k, source, checkpoint, idx['theta'][i], initial, state, values['clean'][:k, :nt], mask)
                    rows.append(result)
            print(f'Material {mid}: verified {len(rows)} endpoints so far', flush=True)
    if rows:
        report = dict(count=len(rows), max_relative_loss_difference=max(r['max_relative_loss_difference'] for r in rows),
                      max_clean_rmse_difference_mM=max(abs(r['clean_rmse_diff_mM']) for r in rows), cases=rows)
        print(json.dumps({k:v for k,v in report.items() if k!='cases'}))
        if not args.partial:
            assert len(rows)==32
            (OUT/'endpoint_audit.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__=='__main__':
    main()

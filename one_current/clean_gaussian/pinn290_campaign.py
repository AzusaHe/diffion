"""Run the 300-material benchmark groups sequentially, resuming verified case checkpoints."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from .pinn290_refinement import (CHECKPOINTS, DOMAINS, METHODS, RESULTS, cohort, context, file_hash,
                                 refresh_training_settings, source_files)
from .fine_df_data import write_json


def jobs():
    for count in (1,3):
        yield "baselines","gaussian_noisy",count,("center","fno","fno_ttt"),0
    for count in (1,3):
        yield "extensions","clean",count,("center","fno"),0
        for domain in ("gaussian_noisy","clean"):
            yield "extensions",domain,count,("center","fno"),1
            yield "extensions",domain,count,("fno_derivatives",),0
    for count in (1,3):
        yield "ttt","clean",count,("fno_ttt",),0
        yield "ttt","clean",count,("fno_ttt",),1
        yield "ttt","gaussian_noisy",count,("fno_ttt",),1


def write_protocol(reference):
    RESULTS.mkdir(exist_ok=True)
    conditions = [dict(domain=d,currents=k,start=s,anchor_weight=a,method=m)
                  for _,d,k,starts,a in jobs() for s in starts for m in METHODS]
    write_json(RESULTS / "protocol.json", dict(
        conditions=conditions, anchor_reference_policy=reference,
        coefficient_center=[.5]*8, observation_grid=[290,151], n_test=300,
        observation_current_protocol="Original selected current or its containing selected triplet.",
        domain_protocol={"clean":"Same clean source bin means and valid times as the clean 290 PINNs.",
                         "gaussian_noisy":"Use Corrected_noisy_data/290_151_noised directly with its valid time mask."},
        cohort="First 300 held-out rows of corrected_noisy_results/material_index.npz.",
        anchor="301 equally spaced concentrations on each observed interval intersected with [0,2]. "
               "Average of the two unsquared relative L2 curve distances, with reference norms floored at 1e-8. "
               "D is in units of 1e-12 m²/s and t+ is dimensionless. Targets remain fixed through every stage.",
        property_labels="Known material coefficients are used for cohort checks and reporting only.",
        fields={"widths":[3,44,47,46,1],"parameters_per_network":4546,"base_activation":"tanh",
                "additive_activations":["sine","tanh","tanh","linear"],
                "base_activations":["tanh","tanh","tanh","linear"],
                "base_and_additive_network_parameters":18184,"material_logits":8,
                "active_parameters":{"standard_joint":9100,"field_prefit":9092,"joint":9100,"correction":9100},
                "observed_velocity":"Velocity reconstructed from the supplied c and time."},
        budget={"standard":{"joint":500},"data_first_correction":{"prefit":236,"joint":139,"correction":125}},
        optimizer={"type":"Adam","betas":[.9,.999],"epsilon":1e-8,"schedule":"Cosine to 1% per original stage.",
                   "standard_field_lr":.001,"standard_material_multiplier":.1,"prefit_lr":.001,
                   "joint_field_lr":.0001,"joint_material_multiplier":10.,
                   "correction_field_lr":.001,"correction_material_multiplier":1.},
        collocation={"residual_points_per_current":64,"quadrature_points_per_bin":2,"residual_rng_seed":0},
        timing="GPU-synchronized wall time, with shared prefit and correction setup charged to each correction pipeline. "
               "Materials with equal observation shapes can reuse CUDA graphs. The first start at a new shape can pay capture time. "
               "Some runs overlap other training on the RTX 4090 and aggregate worker seconds can overlap.",
        weights_location="Per-material field and property snapshots are kept locally under cache/pinn290_refinement."))


def published(domain,count,starts,anchor,reference):
    for start in starts:
        _,_,suffix,expected = context(domain,count,start,anchor,reference)
        for method in METHODS:
            stem = RESULTS / f"{domain}__{count}__{method}__{start}__{suffix}"
            if not stem.with_suffix(".json").exists() or not stem.with_suffix(".npz").exists():
                return False
            meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
            if meta.get("n_test")!=300 or any(meta.get(k)!=v for k,v in expected.items()):
                raise ValueError(f"Published output belongs to a different campaign: {stem}")
    return True


def verify_branches(domain, count, start, anchor, reference):
    """The correction sweep must iterate from identical fields and property coefficients."""
    _,_,suffix,_ = context(domain,count,start,anchor,reference)
    shared = ("ids","current_indices","valid_frames","lo","hi","theta0","theta375","anchor_theta",
              "c_rmse0","v_rmse0","c_rmse375","v_rmse375","base375_hash","correction_initial_hash","stage1_s")
    base = None
    for method in METHODS:
        path = RESULTS / f"{domain}__{count}__{method}__{start}__{suffix}.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["total_updates"],np.full(300,500))
            np.testing.assert_allclose(z["elapsed_s"],z["stage1_s"]+z["stage2_s"],rtol=1.e-12)
            if method=="standard":
                continue
            if base is None:
                base = {key:z[key] for key in shared}
            else:
                for key,expected in base.items():
                    np.testing.assert_array_equal(z[key],expected,err_msg=f"{path.name} {key}")


def completion_manifest(reference):
    """Fingerprint the complete set of evaluated material IDs, starts and final results."""
    files = {}
    newly_fitted = reused = 0
    for _,domain,count,starts,anchor in jobs():
        if not published(domain,count,starts,anchor,reference):
            raise RuntimeError(f"Incomplete campaign for {domain}, {count}, {starts}, anchor {anchor}")
        for start in starts:
            verify_branches(domain,count,start,anchor,reference)
            _,_,suffix,_ = context(domain,count,start,anchor,reference)
            for method in METHODS:
                stem = RESULTS / f"{domain}__{count}__{method}__{start}__{suffix}"
                metadata = stem.with_suffix('.json')
                details = json.loads(metadata.read_text(encoding='utf-8'))
                for path in (metadata,stem.with_suffix('.npz')):
                    files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                if 'reused_clean_result' in details:
                    reused += details['n_test']
                else:
                    newly_fitted += details['n_test']
    source_hashes = {domain:{str(mid):file_hash(source_files(domain)[mid]) for mid in cohort()['ids'][:300]}
                     for domain in DOMAINS}
    write_json(RESULTS / 'completion_manifest.json',dict(
        condition_count=len(files)//2,materials_per_condition=300,newly_fitted_endpoints=newly_fitted,
        reused_clean_endpoints=reused,total_endpoints=newly_fitted+reused,
        source_material_sha256=source_hashes,sha256=files))


def run(part,reference,wait_for_baselines):
    CHECKPOINTS.mkdir(parents=True,exist_ok=True)
    write_protocol(reference)
    if wait_for_baselines:
        # Separate, already-started baseline workers own their checkpoint directories.
        # The final JSON is written only after all compact exports have been verified.
        marker = RESULTS / "gaussian_noisy__3__correction_w100__fno_ttt__anchor0.json"
        while not marker.is_file():
            time.sleep(30)
    for group,domain,count,starts,anchor in jobs():
        if part not in ("all",group):
            continue
        name = f"{domain}_{count}_{'_'.join(starts)}_a{anchor}"
        if anchor and reference!="start":
            name += f"_ref_{reference}"
        log = CHECKPOINTS / f"campaign_{name}.log"
        command = [sys.executable,"-u","-m","one_current.clean_gaussian.pinn290_refinement",
                   "--domain",domain,"--currents",str(count),"--starts",*starts,
                   "--anchors",str(anchor),"--anchor-reference",reference]
        if not published(domain,count,starts,anchor,reference):
            print(f"Starting {name}; {log}",flush=True)
            with log.open("a",encoding="utf-8") as stream:
                subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if not published(domain,count,starts,anchor,reference):
            raise RuntimeError(f"Missing output after {name}")
        for start in starts:
            verify_branches(domain,count,start,anchor,reference)
    refresh_training_settings()
    if all(published(d,k,starts,a,reference) for _,d,k,starts,a in jobs()):
        completion_manifest(reference)
    print("All scheduled PINN groups are complete.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part",choices=("all","baselines","extensions","ttt"),default="all")
    parser.add_argument("--anchor-reference",choices=("start","fno","fno_ttt","fno_derivatives"),default="start")
    parser.add_argument("--after-active-baselines",action="store_true")
    parser.add_argument("--wait-for-slot",action="store_true",
                        help="Wait for the active campaign owner before acquiring the training lock.")
    args = parser.parse_args()
    with campaign_lock(args.wait_for_slot):
        run(args.part,args.anchor_reference,args.after_active_baselines)


@contextmanager
def campaign_lock(wait=False):
    """Keep concurrent invocations from writing the same per-material pack."""
    CHECKPOINTS.mkdir(parents=True,exist_ok=True)
    with (CHECKPOINTS / "campaign.lock").open("a+b") as stream:
        if stream.tell()==0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        while True:
            try:
                if os.name=="nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except OSError as exc:
                import errno
                if not wait or exc.errno not in (errno.EACCES,errno.EAGAIN,errno.EDEADLK):
                    raise
                print("Waiting for the active PINN campaign to release its training slot.",flush=True)
                time.sleep(30)
        yield


if __name__=="__main__":
    main()

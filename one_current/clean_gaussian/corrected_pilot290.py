"""Repeat the eight-material width and budget pilots on supplied 290 × 151 noisy fields."""
import json
import os

import numpy as np
import torch

from . import fine_cv_pinn as cv
from . import pinn290_refinement as native
from .fine_df_data import write_json, write_npz
from one_current.pinn_runs.single_fit_graph import SingleFitGraphCache

ROOT = cv.HERE / "corrected_binned_pinn_results"
DOMAIN = "gaussian_noisy"
METHODS = cv.METHODS
CONFIGS = [("fine_cv_results", cv.BASE_WIDTHS, 400),
           ("fine_cv_double_results", cv.DOUBLE_WIDTHS, 400),
           ("fine_cv_double_500_results", cv.DOUBLE_WIDTHS, 500)]


def init_info(count,start):
    if start == "center":
        return np.full((8,8),.5), "center", [0]*8
    path = ROOT / "starts" / f"{DOMAIN}__{count}__fno_ttt.npz"
    md = json.loads(path.with_suffix(".json").read_text())
    assert md["source_grid"] == [20,13] and md["predictions_sha256"] == native.file_hash(path)
    with np.load(path) as arrays:
        np.testing.assert_array_equal(arrays["ids"],cv.IDS)
        return np.clip(arrays["theta"].astype(float),1e-5,1-1e-5),native.file_hash(path),arrays["ttt_updates"].tolist()


def verified_center_copy(dest, count, extra):
    for method in METHODS:
        source = native.RESULTS / f"{DOMAIN}__{count}__{method}__center__anchor0.npz"
        info = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        assert (info["dataset_revision"],info["source_grid"],info["start"],info["anchor_weight"],info["total_updates"],
                info["per_field_parameters"]) == ("corrected_grid_native_v1",[290,151],"center",0,500,4546)
        with np.load(source) as z:
            arrays = {k:z[k][:8] for k in z if z[k].shape[:1] == (300,)}
        np.testing.assert_array_equal(arrays["ids"], cv.IDS)
        np.testing.assert_array_equal(arrays["theta0"],np.full((8,8),.5))
        for row in range(8):
            y,_,js,_ = native.observation(row,DOMAIN,count)
            np.testing.assert_array_equal(js,arrays["current_indices"][row])
            np.testing.assert_array_equal([np.nanmin(y),np.nanmax(y)],
                                          [arrays["lo"][row],arrays["hi"][row]])
        arrays["updates375"] = np.full(8,375)
        stem = dest / f"{DOMAIN}__{count}__{method}_center"
        info.update(extra, n_test=8, reused_source=source.relative_to(cv.HERE).as_posix(),
                    reused_sha256=native.file_hash(source))
        for key in ("stage1_s","stage2_s","correction_setup_s"):
            info[key] = float(arrays[key].sum())
        info["test_s"] = float(arrays["elapsed_s"].sum())
        write_npz(stem.with_suffix(".npz"),**arrays)
        write_json(stem.with_suffix(".json"),info)


def run():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    os.environ["DIFFION_PINN_GRAPHS"] = "1"
    prep=json.loads((cv.HERE/"corrected_noisy_results/grid290/preparation.json").read_text())
    for start in ("center","fno_ttt"):
        for label,widths,updates in CONFIGS:
            dest = ROOT / label
            dest.mkdir(parents=True,exist_ok=True)
            protocol = json.loads((cv.HERE / label / "protocol.json").read_text())
            protocol.update(source_grid=[290,151],dataset_revision=prep["dataset_revision"],concentration="All supplied valid corrected 290 × 151 cells and frames enter directly.",
                            start_source="Center or corrected 20 × 13 FNO. TTT has 150 steps when a temporal interval exists and zero otherwise.")
            write_json(dest/"protocol.json",protocol)
            for count in (1,3):
                starts, start_hash, ttt = init_info(count,start)
                extra = {k:prep[k] for k in ("source_grid","source_sha256","source_folder","dataset_revision","input_sha256","index_sha256")}
                extra.update(start_sha256=start_hash, initialization_grid=[20,13] if start!="center" else [],ttt_updates_by_id=ttt)
                if updates==500 and start=="center":
                    verified_center_copy(dest,count,extra)
                    continue
                graphs=SingleFitGraphCache(max_graphs=3)
                folder=cv.HERE/"cache/corrected_pilot290"/label/f"{count}_{start}"
                folder.mkdir(parents=True,exist_ok=True)
                def checkpoint(mid):
                    return folder/f"{mid:06d}.pt"
                for row,mid in enumerate(cv.IDS):
                    provenance=dict(extra,source_file_sha256=native.file_hash(native.source_files(DOMAIN)[mid]))
                    cv.fit_observation(mid,DOMAIN,count,start,checkpoint(mid),starts[row],widths,updates,graphs,
                                       lambda: native.observation(row,DOMAIN,count), provenance=provenance)
                cv.aggregate(DOMAIN,count,start,widths,updates,8,destination=dest,checkpoint_for=checkpoint,
                             start_values=starts,extra_meta=extra)
                del graphs
                torch.cuda.empty_cache()
                print(label,count,start,"complete",flush=True)


if __name__ == "__main__":
    run()

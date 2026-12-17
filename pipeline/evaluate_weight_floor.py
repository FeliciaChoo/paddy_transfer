"""
evaluate_weight_floor.py -- Chapter 4: choose the optical-quality weight floor w_min.

    python pipeline/evaluate_weight_floor.py --data data --out data --cv loso

The optical-quality sample weight is  w = max(w_min, Optical_Valid_Fraction).  It is a PRIOR data-reliability weight applied before training: a cloudy season still
carries Sentinel-1 SAR, weather and soil covariates, so it is down-weighted, not discarded. It is separate from the boosting-iteration weights of S-TrAdaBoost.R2,
which stay unconstrained (a donor row that contradicts the target may decay toward zero). Nothing here touches _boost2.py.

Every candidate floor is evaluated on IDENTICAL splits (same held-out granary-years, same random_state, same MADA -> target pairs as the benchmark sweep); only
the floor differs. Decision rule: the floor with the lowest Overall RMSE, subject to East Coast RMSE <= the East Coast RMSE of the unweighted baseline (w_min = 1.00).

Writes  weight_floor_ablation.csv, weight_floor_fold_details.csv, chosen_weight_floor.json  to --out. Config() then loads the winner from data/chosen_weight_floor.json.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acts_transfer import Config                                  # noqa: E402
from acts_transfer.evaluation import evaluate                      # noqa: E402
from acts_transfer.sweep import KG, build_bundle, stage_features   # noqa: E402

CANDIDATES = [(1.00, "1.00 (Unweighted)"), (0.20, "0.20 (Moderate)"), (0.05, "0.05 (Strict)")]
EAST = ["KADA", "KETARA", "IADA Kemasin Semerak", "IADA Pekan", "IADA Rompin"]
WEST = ["MADA", "IADA Barat Laut Selangor", "IADA Kerian", "IADA Pulau Pinang", "IADA Seberang Perak"]
DEFAULT_METHOD = "detrended_residual_transfer"                     # the deployable method; it is the one that takes the optical weights into S-TrAdaBoost.R2


def _rmse(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan


def run_floor(Y, feats, source, targets, floor, method, cv, base_cfg):
    """held-out errors (t/ha) of one method for one floor, over every source -> target pair"""
    cfg = Config(**{**base_cfg.__dict__, "cv_strategy": cv, "trust_weight_floor": floor})
    rows = []
    for tgt in targets:
        b, used = build_bundle(Y, [source], tgt, feats, floor=floor)
        if not used:
            continue
        r = evaluate(b, [method], "ridge", cfg)
        p = r.predictions
        p = p[p.method == method]
        for _, q in p.iterrows():
            rows.append(dict(w_min=floor, granary=tgt, season=int(q.group), y_true_t_ha=q.y_true * 1.0, y_pred_t_ha=q.y_pred, abs_err_t_ha=q.abs_err))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--source", default="MADA")
    ap.add_argument("--cv", default="loso", choices=["loso", "forward"])
    ap.add_argument("--method", default=DEFAULT_METHOD)
    a = ap.parse_args()
    Y = pd.read_csv(os.path.join(a.data, "transfer_stage_dataset.csv"))
    feats = stage_features(Y)
    targets = [g for g in sorted(Y.District.unique()) if g != a.source]
    base_cfg = Config()
    missing = [g for g in EAST + WEST if g not in set(Y.District)]
    if missing:
        print(f"note: not in the data, so not scored: {missing}")
    ofv = pd.to_numeric(Y.Optical_Valid_Fraction, errors="coerce")
    print(f"Optical_Valid_Fraction min {ofv.min():.3f}: rows the floor changes -> " + ", ".join(f"w_min={f:.2f}: {int((ofv < f).sum())}/{len(ofv)}" for f, _ in CANDIDATES))
    t0 = time.time()
    folds = []
    for floor, label in CANDIDATES:
        d = run_floor(Y, feats, a.source, targets, floor, a.method, a.cv, base_cfg)
        d["label"] = label
        folds.append(d)
        print(f"  {label}: {len(d)} held-out granary-seasons ({time.time() - t0:.0f}s)", flush=True)
    F = pd.concat(folds, ignore_index=True)
    F["region"] = np.where(F.granary.isin(EAST), "East", np.where(F.granary.isin(WEST), "West", "Other"))
    F["abs_err_kg_ha"] = F.abs_err_t_ha * KG
    # identical-split check: every floor must have scored exactly the same granary-seasons
    keys = [set(zip(d.granary, d.season)) for d in folds]
    assert all(k == keys[0] for k in keys), "the candidate floors were not scored on identical held-out folds"

    rows = []
    for floor, label in CANDIDATES:
        d = F[F.w_min == floor]
        per_season = d.groupby("season").abs_err_t_ha.apply(_rmse)               # one RMSE per held-out season (a fold of the LOSO split, pooled over granaries)
        rows.append(dict(w_min=floor, label=label, n_folds=len(d),
                         overall_RMSE_t_ha=_rmse(d.abs_err_t_ha), overall_MAE_t_ha=float(d.abs_err_t_ha.mean()),
                         east_RMSE_t_ha=_rmse(d[d.region == "East"].abs_err_t_ha), west_RMSE_t_ha=_rmse(d[d.region == "West"].abs_err_t_ha),
                         fold_RMSE_mean_t_ha=float(per_season.mean()), fold_RMSE_sd_t_ha=float(per_season.std(ddof=1))))
    T = pd.DataFrame(rows)
    base_east = float(T.loc[T.w_min == 1.0, "east_RMSE_t_ha"].iloc[0])
    T["east_ok"] = T.east_RMSE_t_ha <= base_east + 1e-12
    ok = T[T.east_ok]
    best = ok.sort_values(["overall_RMSE_t_ha", "w_min"], ascending=[True, False]).iloc[0]    # ties go to the higher (less aggressive) floor
    T["selected"] = T.w_min == best.w_min

    os.makedirs(a.out, exist_ok=True)
    T.round(4).to_csv(os.path.join(a.out, "weight_floor_ablation.csv"), index=False)
    F.round(5).to_csv(os.path.join(a.out, "weight_floor_fold_details.csv"), index=False)
    chosen = dict(selected_w_min=float(best.w_min), label=best.label, rule="lowest overall RMSE subject to East Coast RMSE <= unweighted (w_min=1.00) East Coast RMSE",
                  method=a.method, cv=a.cv, source=a.source, candidates=[float(f) for f, _ in CANDIDATES],
                  rows_changed_by_floor={f"{f:.2f}": int((ofv < f).sum()) for f, _ in CANDIDATES}, evaluated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with open(os.path.join(a.out, "chosen_weight_floor.json"), "w", encoding="utf-8") as fh:
        json.dump(chosen, fh, indent=2)
    show = T.assign(RMSE_mean_sd=lambda d: d.fold_RMSE_mean_t_ha.round(3).astype(str) + " ± " + d.fold_RMSE_sd_t_ha.round(3).astype(str))
    print(show[["label", "overall_RMSE_t_ha", "overall_MAE_t_ha", "east_RMSE_t_ha", "west_RMSE_t_ha", "RMSE_mean_sd", "east_ok", "selected"]].round(4).to_string(index=False))
    print(f"\nselected w_min = {best.w_min:.2f}  -> {os.path.join(a.out, 'chosen_weight_floor.json')}")


if __name__ == "__main__":
    main()

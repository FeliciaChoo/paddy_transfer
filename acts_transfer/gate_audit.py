"""Per-granary gate audit: WHICH conditions of the Negative-Transfer Safeguard Gate each granary passed or failed, under the default gate and under the stricter one.

This is a READ-ONLY view. It adds no rule and no threshold: it re-runs `modelchoice.choose` on the evaluation results already stored for each granary, once with
nt_gate = "delta_nt" (default) and once with "delta_nt+stats" (stricter), and lays the conditions side by side.
The sign-off registry (results/governance_registry.json) is NOT touched: it records human decisions, this table records automatic diagnostics.
"""
import pandas as pd

from .config import Config
from .modelchoice import choose

DEFAULT_CONDITIONS = ("0 Delta_NT < 0", "Criterion 1 domain relevance", "deployable", "5 not an override run", "sweep qualified")      # + the common-seasons condition, named by the config
STRICT_EXTRA = ("1 lower MAE than best baseline", "2 interval excludes zero", "3 also better leave-one-out")                         # + the adopt_min_seasons condition


def _cfg(cfg: Config, gate: str) -> Config:
    return Config(**{**cfg.__dict__, "nt_gate": gate})


def first_failed(flags: dict, order):
    """the first condition (in the order the gate reads them) that is False, or '' when all hold"""
    return next((k for k in order if not flags.get(k, True)), "")


def gate_audit(payloads: dict, cfg: Config = None) -> pd.DataFrame:
    """payloads: {granary: AutoML payload (needs eval_results and donor_table)}  ->  one row per granary"""
    cfg = cfg or Config()
    seasons_key, adopt_key = f"at least {cfg.min_test_seasons} common seasons", f"4 at least {cfg.adopt_min_seasons} held-out seasons"
    d_order = (DEFAULT_CONDITIONS[0], seasons_key) + DEFAULT_CONDITIONS[1:]
    s_order = d_order + STRICT_EXTRA + (adopt_key,)
    rows = []
    for g in sorted(payloads):
        p = payloads[g]
        res = p["eval_results"]
        d = choose(res, _cfg(cfg, "delta_nt"), override_used=False)
        s = choose(res, _cfg(cfg, "delta_nt+stats"), override_used=False)
        t = d["table"]
        bt = d.get("best_transfer")
        r = t[t.method == bt].iloc[0].to_dict() if len(t) and bt in set(t.method) else {}
        dt = p.get("donor_table")
        rm = d.get("rmse", {})
        k = lambda name: round(1000 * rm[name], 1) if name in rm else float("nan")
        rows.append({
            "granary": g, "best_transfer": bt, "seasons_compared": int(r.get("seasons compared", 0)),
            "delta_nt_kg_ha": round(1000 * r["Delta_NT (RMSE)"], 1) if "Delta_NT (RMSE)" in r else float("nan"), "delta_nt_baseline": r.get("Delta_NT baseline", ""),
            "rmse_best_transfer_kg_ha": k(bt) if bt else float("nan"), "rmse_persistence_kg_ha": k("persistence"), "rmse_season_trend_kg_ha": k("season_trend"),
            "rmse_target_only_kg_ha": k("target_only"),
            "max_donor_auc": round(float(dt["Domain AUC"].max()), 3) if dt is not None and len(dt) else float("nan"),
            "donors_flagged": int((dt["Status"] != "Included").sum()) if dt is not None and len(dt) and "Status" in dt else 0,
            **{c: bool(r.get(c, True)) for c in d_order + STRICT_EXTRA + (adopt_key,)},
            "default_gate_passed": bool(d["transfer_supported"]), "default_selected": d["selected"], "default_first_failed": first_failed(r, d_order),
            "strict_gate_passed": bool(s["transfer_supported"]), "strict_selected": s["selected"], "strict_first_failed": first_failed(r, s_order),
        })
    return pd.DataFrame(rows)

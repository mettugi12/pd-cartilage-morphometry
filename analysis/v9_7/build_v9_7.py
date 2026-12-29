"""v9.7 — shape-based interpolation replaces the depth super-resolution (DSR) network (Sci Rep R2, 2026-12-22).

ONE algorithm change from v9.4b / v9.6: the step that fills in the sections between the acquired
PD/IW sections. The network (RECON v1) is replaced by shape-based (signed-distance) interpolation
between the acquired label sections (v9.5/analysis/r2_interp_densify.py, method `sdf`). Everything
else is the v9_4b pipeline: same segmentation, same registration, same thickness method, same
regions. Every knee and both visits were re-measured on the same machine in one run
(v9.5/analysis/r2_run_ablation.py --set long --method sdf; logs v9.5/results/run_r2_sdf_long_shard*of6.log).

Because no trained network is left in the measurement, participants of the network's training
pool are no longer excluded: the primary set is every knee that passes registration QC (minus participants of the segmentation dataset, 2026-12-24), one knee
per participant.

Steps
  0 QC + frames   registration QC recomputed on THIS run (final ASSD > 2.0 mm in either bone, or
                  |translation| > 30 mm), then one knee per participant (seed 42) among the passing
                  knees — the v9 procedure, order and seed unchanged
                  -> results/v9_7_qc_flags.{csv,md}, v9_7_{prog,nonprog}_{qcpass,primary,nopool}.csv
  1 endpoints     -> results/v9_7_endpoints_{primary,nopool}.{json,md}
                     primary = all QC-pass knees; nopool = participants of either DSR training stage
                     removed (the v9.6 primary definition) -> sensitivity
  2 cross-sectional -> results/v9_7_cross_sectional_abs.{json,md}, figures/FigureS5_regional_abs_BA.png
  3 scatter figure  -> figures/Figure3_regional_abs_scatter.{png,json}
  4 longitudinal figures -> figures (ROC, distributions, change scatter, Bland–Altman of change)
  5 Table 1       -> results/v9_7_cohort_characteristics.{md,csv}
  6 QC decomposition -> results/v9_7_qc_decomposition.{json,md}
  7 network vs interpolation, same knees, paired bootstrap -> results/v9_7_network_vs_interpolation.{json,md}

Usage: python build_v9_7.py [--dry_run] [--n_run N] [--n_boot 2000] [--steps 0,1,2,3,4,5,6,7]
  --dry_run : compute and print steps 0, 1 and 7, write nothing (steps 2–6 are skipped)
  --n_run N : first N knees of each arm only (spot check; implies nothing is written)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
FIG = HERE.parent / "manuscript" / "figures"
COMPAT = RES / "_compat"          # the same frames under the file names the v9 / v9.4 scripts read
ROOT = HERE.parent.parent
V94, V95, V9RES = ROOT / "v9.4", ROOT / "v9.5", ROOT / "v9" / "results"
LAE = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/LAE_training_data")
TAG = "v9_7"
ASSD_MAX, T_MAX = 2.0, 30.0
REGIONS = ["cMF", "cLF", "MT", "LT", "aMT", "cMT", "pMT", "aLT", "cLT", "pLT", "MFTC", "LFTC"]
ECK = ["cMF", "cLF", "MT", "LT", "MFTC", "LFTC"]
for p in (V94 / "analysis", ROOT / "v9" / "analysis", V95 / "analysis"):
    sys.path.insert(0, str(p))

# The last three knees of shard 6 were processed by two workers writing to one log, so their lines
# are interleaved and the sequential parser mis-assigns them. Values read from the log by hand
# (both workers printed identical numbers): femur start, final, |t|; tibia start, final, |t|.
LOG_FIX = {
    ("P247", "LEFT"): (3.72, 0.61, 8.14, 3.74, 0.72, 9.21),
    ("P100", "LEFT"): (4.20, 4.21, 15.76, 5.01, 3.51, 4.77),
    ("P179", "LEFT"): (4.58, 0.52, 13.36, 4.36, 0.65, 11.58),
}
ICP_COLS = ["fem_assd_start", "fem_assd", "fem_t", "tib_assd_start", "tib_assd", "tib_t"]


def dsr_pool() -> set[int]:
    """Participants with a label volume in either DSR training stage (as v9.6)."""
    import endpoints_v9_4 as ep
    meta = json.loads(zipfile.ZipFile(LAE / "LAE_training_data.zip").read("metadata.json").decode("utf-8"))
    return ep.pool_pids() | {int(k.split("_")[0]) for k in meta}


def seg_participants() -> set[int]:
    """OAI participants with a manually labelled PD/IW scan in the segmentation dataset (any split)."""
    import os, re
    d = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT")
    return {int(m.group(1)) for f in os.listdir(d) for m in [re.match(r"(\d{7})_IW_TSE_", f)] if m}


def qc_flags() -> pd.DataFrame:
    from r2_qc_failures import parse_logs
    icp = parse_logs(str(V95 / "results" / "run_r2_sdf_long_shard*of6.log")).set_index(["pid", "side"])
    for k, v in LOG_FIX.items():
        icp.loc[k, ICP_COLS] = v
    old = pd.read_csv(V9RES / "v9_qc_flags.csv")[["arm", "pid", "side", "icp_fail"]].rename(columns={"icp_fail": "fail_network_run"})
    m = old.merge(icp.reset_index(), on=["pid", "side"], how="left")
    if m.fem_assd.isna().any():
        raise SystemExit(f"registration lines missing for {int(m.fem_assd.isna().sum())} knees")
    assd = (m.fem_assd > ASSD_MAX) | (m.tib_assd > ASSD_MAX)
    tr = (m.fem_t > T_MAX) | (m.tib_t > T_MAX)
    m["icp_fail"] = assd | tr
    m["cause"] = np.select([assd & tr, assd, tr], ["both", "surface distance only", "translation only"], "pass")
    m["qc_pass_primary"] = ~m.icp_fail
    return m


def paired_auc(p: pd.DataFrame, s: pd.DataFrame, a: str, b: str, n_boot: int, seed: int = 42) -> dict:
    """AUC of column a and column b on the same knees, and their difference (b − a), paired bootstrap."""
    from aggregate_discrimination_v8b import auc_mw
    rng = np.random.default_rng(seed)
    pa, pb, sa, sb = (x.to_numpy(float) for x in (p[a], p[b], s[a], s[b]))
    d = np.empty(n_boot)
    for i in range(n_boot):
        ip, is_ = rng.integers(0, len(pa), len(pa)), rng.integers(0, len(sa), len(sa))
        d[i] = auc_mw(pb[ip], sb[is_]) - auc_mw(pa[ip], sa[is_])
    A, B = float(auc_mw(pa, sa)), float(auc_mw(pb, sb))
    pval = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return dict(a=A, b=B, diff=B - A, ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p=pval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--steps", default="0,1,2,3,4,5,6,7")
    a = ap.parse_args()
    steps = {int(s) for s in a.steps.split(",")}
    write = not (a.dry_run or a.n_run)
    import endpoints_v9_4 as ep
    from aggregate_v8b import dedup

    la = pd.read_csv(V95 / "results" / "r2_sdf_long_abs.csv"); la["pid"] = la.pid.astype(int)
    net = pd.read_csv(V94 / "results" / "v9_4b_long_abs.csv"); net["pid"] = net.pid.astype(int)
    pool = dsr_pool()

    # ---------------------------------------------------------------- 0: QC on this run, then one knee per participant
    fl = qc_flags()
    L = ["# v9.7 — registration quality control recomputed on the interpolation run", "",
         f"Rule (unchanged): final ASSD > {ASSD_MAX} mm in either bone, or |translation| > {T_MAX:.0f} mm. "
         f"Registration lines parsed for {len(fl)} of {len(fl)} processed knees.", "",
         "| Arm | processed | excluded | surface distance only | translation only | both | excluded in the network run |", "|---|--:|--:|--:|--:|--:|--:|"]
    for arm, g in fl.groupby("arm"):
        f = g[g.icp_fail]
        L.append(f"| {arm} | {len(g)} | {len(f)} | {int((f.cause == 'surface distance only').sum())} | {int((f.cause == 'translation only').sum())} | "
                 f"{int((f.cause == 'both').sum())} | {int(g.fail_network_run.sum())} |")
    ch = fl[fl.icp_fail != fl.fail_network_run]
    L += ["", f"Flag differs from the network run in {len(ch)} of {len(fl)} knees:", "",
          "| Arm | Knee | Network run | Interpolation run | femur ASSD (mm) | tibia ASSD (mm) | femur / tibia translation (mm) |", "|---|---|---|---|--:|--:|--:|"]
    L += [f"| {r.arm} | {r.pid}_{r.side} | {'excluded' if r.fail_network_run else 'kept'} | {'excluded' if r.icp_fail else 'kept'} | "
          f"{r.fem_assd:.2f} | {r.tib_assd:.2f} | {r.fem_t:.1f} / {r.tib_t:.1f} |" for r in ch.itertuples()]
    frames = {}
    for arm, cohort, fn in (("progressor", "progressor", "prog"), ("stable", "nonprogressor", "nonprog")):
        ok = fl[(fl.arm == arm) & fl.qc_pass_primary]
        rows = dedup([dict(pid=int(r.pid), side=r.side) for r in ok.itertuples()])        # QC first, then the seed-42 draw (v9)
        keys = pd.DataFrame(rows)
        t = keys.merge(la[la.cohort == cohort], on=["pid", "side"], how="left")
        if t.pd_MFTC_d.isna().any():
            raise SystemExit(f"{arm}: {int(t.pd_MFTC_d.isna().sum())} QC-pass knees without a measurement")
        t = t[["pid", "side", "cohort", "KL_00"] + [f"pd_{r}_d" for r in REGIONS] + [f"eck_{r}_d" for r in ECK]]
        if a.n_run:
            t = t.head(a.n_run)
        frames[fn] = t
    p_all, s_all = frames["prog"], frames["nonprog"]
    # 2026-12-24: participants with a manually labelled PD/IW scan in the segmentation dataset (training, validation or
    # test of the nnU-Net) are excluded from the primary set — 5 participants, 6 knees, 4 of them the labelled 48-month scan
    # itself (results/v9_7_overlap_audit.md, v9_7_segdata_visit_check.md). Excluded after the seed-42 draw, so the other knees
    # are unchanged. The set before this exclusion is kept as the sensitivity set `withseg`.
    segp = seg_participants()
    nos = lambda d: d[~d.pid.isin(segp)].reset_index(drop=True)
    frames_all = dict(frames)
    frames = {k: nos(v) for k, v in frames.items()}
    sets = {"primary": (frames["prog"], frames["nonprog"]),
            "nopool": (nos(p_all[~p_all.pid.isin(pool)]), nos(s_all[~s_all.pid.isin(pool)])),
            "withseg": (p_all, s_all)}
    L += ["", f"QC-pass knees: {int(fl[fl.arm == 'progressor'].qc_pass_primary.sum())} progressor, {int(fl[fl.arm == 'stable'].qc_pass_primary.sum())} stable. "
          f"One knee per participant (seed 42): {len(p_all)} / {len(s_all)}. "
          f"Without participants of the segmentation dataset: **{len(sets['primary'][0])} / {len(sets['primary'][1])}** (primary). "
          f"Also without participants of either DSR training stage: {len(sets['nopool'][0])} / {len(sets['nopool'][1])} (sensitivity)."]
    print("\n".join(L))
    if write:
        RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True); COMPAT.mkdir(exist_ok=True)
        (RES / f"{TAG}_qc_flags.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        fl.to_csv(RES / f"{TAG}_qc_flags.csv", index=False)
        shutil.copyfile(V95 / "results" / "r2_sdf_long_abs.csv", RES / f"{TAG}_long_abs.csv")
        for fn, t in frames.items():
            frames_all[fn].to_csv(RES / f"{TAG}_{fn}_qcpass.csv", index=False)
            t.to_csv(COMPAT / f"v9_{fn}_qcpass.csv", index=False)                 # read by cross-sectional scripts
            t.to_csv(COMPAT / f"{TAG}_{fn}_leakfree.csv", index=False)            # read by figure scripts (= primary)
            t.to_csv(COMPAT / f"v9_1_{fn}_leakfree.csv", index=False)             # read by the Table 1 script
        # the compat copies feed the cross-sectional, Table 1 and QC-decomposition scripts: segmentation-dataset participants removed
        fl[~fl.pid.isin(segp)].assign(orient_flag=False, icp_indeterminate=False).to_csv(COMPAT / "v9_qc_flags.csv", index=False)
        la[~la.pid.isin(segp)].to_csv(COMPAT / f"{TAG}_long_abs.csv", index=False)

    # ---------------------------------------------------------------- 1: endpoints
    if 1 in steps:
        for name, (p, s) in sets.items():
            E = ep.compute(p, s, a.n_boot)
            text = ep.digest(E, name).replace("# v9.3 endpoints", "# v9.7 endpoints")
            print(text)
            if write:
                (RES / f"{TAG}_endpoints_{name}.json").write_text(json.dumps(E, indent=1, default=float), encoding="utf-8")
                (RES / f"{TAG}_endpoints_{name}.md").write_text(text, encoding="utf-8")
                p.to_csv(RES / f"{TAG}_prog_{name}.csv", index=False); s.to_csv(RES / f"{TAG}_nonprog_{name}.csv", index=False)

    # ---------------------------------------------------------------- 7: network vs interpolation on the same knees
    if 7 in steps:
        M = ["# v9.7 — DSR network vs shape-based interpolation on the same knees", "",
             "Knees: one knee per participant that passes registration QC in BOTH runs (network run: v9_4b; interpolation run: v9.7). "
             "The knee of a two-knee participant is the one drawn for v9.7. AUC difference = interpolation − network, paired bootstrap "
             f"({a.n_boot} resamples, seed 42; progressors and stable knees resampled separately, the same resample for both methods).", ""]
        okn = fl[~fl.fail_network_run][["pid", "side"]]
        J = {}
        for name, (p, s) in sets.items():
            cmp_ = []
            for t in (p, s):
                k = t[["pid", "side"] + [f"eck_{r}_d" for r in ep.REG_MED]].merge(okn, on=["pid", "side"])
                k = k.merge(la[["pid", "side"] + [f"pd_{r}_d" for r in ep.REG_MED]], on=["pid", "side"])
                k = k.merge(net[["pid", "side"] + [f"pd_{r}_d" for r in ep.REG_MED]], on=["pid", "side"], suffixes=("_sdf", "_net"))
                cmp_.append(k)
            P, S = cmp_
            M += [f"## {name} set — {len(P)} progressors / {len(S)} stable knees with both measurements", "",
                  "| Region | AUC network | AUC interpolation | Difference (95% CI) | P | AUC manual DESS | Manual − interpolation (95% CI) | P | r, progressor change vs manual (network / interpolation) |",
                  "|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
            J[name] = {"n_prog": len(P), "n_stab": len(S)}
            for r in ep.REG_MED:
                x = paired_auc(P, S, f"pd_{r}_d_net", f"pd_{r}_d_sdf", a.n_boot)
                y = paired_auc(P, S, f"pd_{r}_d_sdf", f"eck_{r}_d", a.n_boot)
                rn = float(np.corrcoef(P[f"pd_{r}_d_net"], P[f"eck_{r}_d"])[0, 1]); rs = float(np.corrcoef(P[f"pd_{r}_d_sdf"], P[f"eck_{r}_d"])[0, 1])
                J[name][r] = {"network_vs_interpolation": x, "interpolation_vs_manual": y, "r_network": rn, "r_interpolation": rs}
                M.append(f"| {r} | {x['a']:.3f} | {x['b']:.3f} | {x['diff']:+.3f} ({x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}) | {x['p']:.3f} | "
                         f"{y['b']:.3f} | {y['diff']:+.3f} ({y['ci'][0]:+.3f}, {y['ci'][1]:+.3f}) | {y['p']:.3f} | {rn:.2f} / {rs:.2f} |")
            M.append("")
        print("\n".join(M))
        if write:
            (RES / f"{TAG}_network_vs_interpolation.md").write_text("\n".join(M) + "\n", encoding="utf-8")
            (RES / f"{TAG}_network_vs_interpolation.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    if not write:
        print("[dry_run / n_run] nothing written; steps 2-6 skipped"); return

    # ---------------------------------------------------------------- 2–6: v9 / v9.4 scripts pointed at this version
    argv0 = sys.argv
    if 2 in steps or 3 in steps:
        import cross_sectional_abs_v9_4 as cs
        cs.RES, cs.FIG, cs.V9RES, cs.pool_pids = RES, FIG, COMPAT, (lambda: set())
        if 2 in steps:
            sys.argv = ["cross_sectional_abs_v9_4.py", "--source", TAG, "--figure"]; cs.main()
            f = RES / f"{TAG}_cross_sectional_abs.md"
            f.write_text(f.read_text(encoding="utf-8").replace("frame `leakfree`", "primary set"), encoding="utf-8")
        if 3 in steps:
            import make_figure_cross_sectional_scatter_v9_4 as sc
            sc.RES, sc.FIG, sc.V9RES, sc.pool_pids = RES, FIG, COMPAT, (lambda: set())
            sys.argv = ["make_figure_cross_sectional_scatter_v9_4.py", "--source", TAG]; sc.main()
    if 4 in steps:
        os.environ["PDDESS_SOURCE"] = TAG; os.environ["PDDESS_FRAME"] = "leakfree"
        import make_figures_long_v9_4 as fl_
        import make_figures_v9_4 as fm
        for m in (fl_, fm):
            m.RESULTS, m.FIGDIR = COMPAT, FIG
            sys.argv = [m.__name__ + ".py"]; m.main()
    if 5 in steps:
        import cohort_characteristics_v9_1 as cc
        cc.RES = COMPAT
        sys.argv = ["cohort_characteristics_v9_1.py"]; cc.main()
        for ext in ("md", "csv"):
            shutil.copyfile(COMPAT / f"v9_1_cohort_characteristics.{ext}", RES / f"{TAG}_cohort_characteristics.{ext}")
        t = (RES / f"{TAG}_cohort_characteristics.md").read_text(encoding="utf-8").replace("# Table 1 (v9.1)", "# Table 1 (v9.7)").replace(
            "one knee per participant, and exclusion of depth-network training-pool participants", "one knee per participant (no training-pool exclusion: no trained network in the between-section step)")
        (RES / f"{TAG}_cohort_characteristics.md").write_text(t, encoding="utf-8")
    if 6 in steps:
        import qc_decomposition_v9_4 as qd
        qd.RES, qd.V9RES = COMPAT, COMPAT
        sys.argv = ["qc_decomposition_v9_4.py", "--source", TAG]; qd.main()
        for ext in ("md", "json"):
            q = (COMPAT / f"{TAG}_qc_decomposition.{ext}").read_text(encoding="utf-8").replace("Registration only (150/151 set)", "Registration only (primary set)")
            (RES / f"{TAG}_qc_decomposition.{ext}").write_text(q, encoding="utf-8")
    sys.argv = argv0
    print("[v9.7] done")


if __name__ == "__main__":
    main()

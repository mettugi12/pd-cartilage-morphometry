"""R2 (Sci Rep revision) — B2: the knees excluded by registration quality control (Reviewer 1, point 15).

1. Recomputes the QC rule (final ASSD > 2.0 mm in either bone, or |translation| > 30 mm) from the
   registration lines of the v9_4b run logs, i.e. from the pipeline that produced the paper's
   numbers, and compares it with the stored flags (v9/results/v9_qc_flags.csv, derived in v9).
2. Classifies each excluded knee by the criterion it failed.
3. Sensitivity analysis without any rerun: knees that failed ONLY the translation criterion
   (surfaces matched to within 2.0 mm in both bones) are re-included where their participant is
   not already represented, the in-house training-pool participants are excluded as in the
   primary set, and the endpoints are recomputed (endpoints_v9_4.compute).

Usage: python r2_qc_failures.py [--dry_run] [--n_run N] [--n_boot 2000]
  --n_run N limits the rescued knees to the first N (spot check); --dry_run writes nothing.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
V94 = HERE.parent.parent / "v9.4"
V9RES = HERE.parent.parent / "v9" / "results"
ASSD_MAX, T_MAX = 2.0, 30.0
ICP_RE = re.compile(r"ASSD\s+([\d.]+)\S([\d.]+)mm\s+\|t\|=([\d.]+)mm")
KNEE_RE = re.compile(r"\[\d+/\d+\]\s+(\d+)_(LEFT|RIGHT)")
SKIP_RE = re.compile(r"\[skip\]\s+(\d+)_(LEFT|RIGHT)")
sys.path.insert(0, str(V94 / "analysis"))


def parse_logs(pattern: str) -> pd.DataFrame:
    out = {}
    for lp in sorted(glob.glob(pattern)):
        icps = []
        for line in open(lp, encoding="utf-8", errors="replace"):
            m = ICP_RE.search(line)
            if m:
                icps.append(tuple(float(g) for g in m.groups())); continue
            if SKIP_RE.search(line):
                icps = []; continue
            k = KNEE_RE.search(line)
            if k:
                if len(icps) >= 2:   # femur then tibia
                    out[(int(k.group(1)), k.group(2))] = dict(
                        fem_assd_start=icps[-2][0], fem_assd=icps[-2][1], fem_t=icps[-2][2],
                        tib_assd_start=icps[-1][0], tib_assd=icps[-1][1], tib_t=icps[-1][2])
                icps = []
    return pd.DataFrame.from_dict(out, orient="index").rename_axis(["pid", "side"]).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    L = []

    def say(s=""):
        print(s); L.append(s)

    icp = parse_logs(str(V94 / "results" / "run_v9_4b_shard*of10.log"))
    fl = pd.read_csv(V9RES / "v9_qc_flags.csv")
    m = fl.merge(icp, on=["pid", "side"], how="left")
    m["assd_fail"] = (m.fem_assd > ASSD_MAX) | (m.tib_assd > ASSD_MAX)
    m["t_fail"] = (m.fem_t > T_MAX) | (m.tib_t > T_MAX)
    m["fail_now"] = m.assd_fail | m.t_fail
    m["cause"] = "pass"
    m.loc[m.assd_fail & ~m.t_fail, "cause"] = "surface distance only"
    m.loc[~m.assd_fail & m.t_fail, "cause"] = "translation only"
    m.loc[m.assd_fail & m.t_fail, "cause"] = "both"

    say("# R2 — knees excluded by registration quality control")
    say()
    say(f"Registration metrics parsed from the v9_4b run logs for {int(m.fem_assd.notna().sum())} of {len(m)} processed knees.")
    say(f"Stored flag vs rule recomputed on the v9_4b registration: agree in {int((m.icp_fail == m.fail_now).sum())} of {len(m)} knees.")
    say()
    say("| Arm | processed | excluded | participants | surface distance only (> 2.0 mm) | translation only (> 30 mm) | both |")
    say("|---|--:|--:|--:|--:|--:|--:|")
    for arm, g in m.groupby("arm"):
        f = g[g.fail_now]
        say(f"| {arm} | {len(g)} | {len(f)} | {f.pid.nunique()} | {int((f.cause == 'surface distance only').sum())} | "
            f"{int((f.cause == 'translation only').sum())} | {int((f.cause == 'both').sum())} |")
    f = m[m.fail_now]
    worst = f[["fem_assd", "tib_assd"]].max(axis=1)
    say()
    say(f"Excluded knees, worse final surface distance of the two bones: median {worst.median():.2f} mm "
        f"(range {worst.min():.2f}–{worst.max():.2f}); ≤ 2.5 mm in {int((worst <= 2.5).sum())}, > 2.5 mm in {int((worst > 2.5).sum())}. "
        f"Failing bone among surface-distance failures: femur only {int(((f.fem_assd > ASSD_MAX) & ~(f.tib_assd > ASSD_MAX)).sum())}, "
        f"tibia only {int((~(f.fem_assd > ASSD_MAX) & (f.tib_assd > ASSD_MAX)).sum())}, both {int(((f.fem_assd > ASSD_MAX) & (f.tib_assd > ASSD_MAX)).sum())}.")
    ok = m[~m.fail_now]
    say(f"Retained knees: final surface distance femur median {ok.fem_assd.median():.2f} mm (max {ok.fem_assd.max():.2f}), "
        f"tibia median {ok.tib_assd.median():.2f} mm (max {ok.tib_assd.max():.2f}); largest translation {ok[['fem_t', 'tib_t']].max().max():.1f} mm.")
    say(f"Starting surface distance before registration (all knees): femur median {m.fem_assd_start.median():.1f} mm, tibia {m.tib_assd_start.median():.1f} mm; "
        f"excluded knees femur {f.fem_assd_start.median():.1f} mm, tibia {f.tib_assd_start.median():.1f} mm.")

    # ---- sensitivity: re-include translation-only knees
    import endpoints_v9_4 as ep
    ep.SOURCE = "v9_4b"; ep.RES = V94 / "results"
    p, s = ep.load_frame("leakfree")
    pool = ep.pool_pids()
    la = pd.read_csv(V94 / "results" / "v9_4b_long_abs.csv"); la["pid"] = la.pid.astype(int)
    resc = m[m.cause == "translation only"][["arm", "pid", "side"]]
    if a.n_run:
        resc = resc.head(a.n_run)
    have = set(p.pid) | set(s.pid)
    add = {"progressor": [], "stable": []}
    n_pool = n_dup = 0
    seen = set()
    for r in resc.sort_values(["pid", "side"]).itertuples():
        if r.pid in pool:
            n_pool += 1; continue
        if (r.arm, r.pid) in seen or r.pid in (set(p.pid) if r.arm == "progressor" else set(s.pid)):
            n_dup += 1; continue
        row = la[(la.pid == r.pid) & (la.side == r.side)]
        if len(row) and row.pd_MFTC_d.notna().all():
            add[r.arm].append(row[p.columns]); seen.add((r.arm, r.pid))
    p2 = pd.concat([p] + add["progressor"], ignore_index=True)
    s2 = pd.concat([s] + add["stable"], ignore_index=True)
    say()
    say("## Sensitivity analysis: translation-only knees re-included")
    say()
    say(f"{len(resc)} knees failed only the translation criterion; {n_pool} belong to training-pool participants and "
        f"{n_dup} to participants already represented in that arm; {len(p2) - len(p)} progressors and {len(s2) - len(s)} stable knees were added "
        f"({len(have)} participants in the primary set).")
    E = {"primary": ep.compute(p, s, a.n_boot), "translation_only_reincluded": ep.compute(p2, s2, a.n_boot)}
    say()
    say("| Region | Set | n prog / stable | AUC PD/IW (95% CI) | AUC manual DESS | Between-arm ratio (95% CI) | Stable PD/IW − manual (μm, 95% CI) | Progressor r | PD/IW SRM |")
    say("|---|---|--:|--:|--:|--:|--:|--:|--:|")
    for r in ep.REG_MED:
        for tag in E:
            e = E[tag]; t3, dr, t2 = e["table3"][r], e["drift"][r], e["table2"][r]
            say(f"| {r} | {tag.replace('_', ' ')} | {e['n_prog']} / {e['n_stab']} | {t3['pd']['auc']:.3f} ({t3['pd']['auc_ci'][0]:.2f}, {t3['pd']['auc_ci'][1]:.2f}) | "
                f"{t3['q']['auc']:.3f} | {dr['ratio']:.2f} ({dr['ratio_ci'][0]:.2f}, {dr['ratio_ci'][1]:.2f}) | "
                f"{dr['stab_drift']:.0f} ({dr['stab_drift_ci'][0]:.0f}, {dr['stab_drift_ci'][1]:.0f}) | {t2['r']:.2f} | {t2['pd_srm']:.2f} |")
    say()
    say("Not done here: re-registration of the surface-distance failures with a different initialisation "
        "(needs a change to the registration code and a rerun of those knees).")
    if a.dry_run:
        print("\n[dry_run] nothing written"); return
    (RES / "r2_qc_failures.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    m.to_csv(RES / "r2_qc_failures.csv", index=False)
    (RES / "r2_qc_failures.json").write_text(json.dumps(E, indent=1, default=float), encoding="utf-8")
    print("wrote", RES / "r2_qc_failures.md")


if __name__ == "__main__":
    main()

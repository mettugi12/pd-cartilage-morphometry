"""v9.7 — Table S1 restricted to held-out test scans whose participant has no scan in training or validation.

The Dataset204 split was made per scan; 6 of the 44 test scans (3 OAI, 3 hospital) come from participants who
also have a scan (other knee or other date) in training or validation (results/v9_7_overlap_audit.md).
Per-scan metrics are taken unchanged from v9/results/v9_1_seg_test_percase.csv. Hospital identifiers are
used to match and are never written.

Output: ../results/v9_7_seg_test_independent.{md,csv}   Usage: python seg_test_independent_v9_7.py [--dry_run] [--n_run N]
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
STUDY = HERE.parent.parent
sys.path.insert(0, str(STUDY.parent.parent / "Repos" / "knee-mr-seg" / "training"))


def participant(case: str) -> str:
    t = case.split("_")
    return t[0] if re.fullmatch(r"9\d{6}", t[0]) else t[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--n_run", type=int)
    a = ap.parse_args()
    import create_splits as cs
    si = cs.load_split_info()
    dev = {participant(x) for x in si["train"] + si["val"]}
    d = pd.read_csv(STUDY / "v9" / "results" / "v9_1_seg_test_percase.csv")
    d["independent"] = ~d.case.map(participant).isin(dev)
    cases = d.drop_duplicates("case")
    if a.n_run:
        d = d[d.case.isin(cases.case.head(a.n_run))]; cases = cases.head(a.n_run)
    n = lambda q: f"{int(q.sum())}"
    L = ["# v9.7 — held-out segmentation performance on participant-independent test scans", "",
         f"Test scans: {len(cases)} ({n(cases.source == 'OAI')} OAI, {n(cases.source == 'hospital')} hospital). "
         f"Participant also in training or validation: {n(~cases.independent)} "
         f"({n(~cases.independent & (cases.source == 'OAI'))} OAI, {n(~cases.independent & (cases.source == 'hospital'))} hospital). "
         f"Independent: {n(cases.independent)} ({n(cases.independent & (cases.source == 'OAI'))} OAI, {n(cases.independent & (cases.source == 'hospital'))} hospital).", "",
         "Values mean (SD); per-scan metrics as in the original evaluation.", "",
         "| Structure | Dice, all | Dice, OAI | Dice, hospital | HD95 mm, all | ASSD mm, all | Dice, all 44 scans | Dice, the excluded scans |", "|---|--:|--:|--:|--:|--:|--:|--:|"]
    ms = lambda x, k=3: f"{x.mean():.{k}f} ({x.std(ddof=1):.{k}f})"
    rows = []
    for lab, g in d.groupby("label", sort=True):
        i = g[g.independent]
        L.append(f"| {g.structure.iloc[0]} | {ms(i.dice)} | {ms(i[i.source == 'OAI'].dice)} | {ms(i[i.source == 'hospital'].dice)} | "
                 f"{ms(i.hd95, 2)} | {ms(i.assd, 2)} | {ms(g.dice)} | {ms(g[~g.independent].dice)} |")
        rows.append(dict(structure=g.structure.iloc[0], dice_all=i.dice.mean(), dice_all_sd=i.dice.std(ddof=1),
                         dice_oai=i[i.source == "OAI"].dice.mean(), dice_oai_sd=i[i.source == "OAI"].dice.std(ddof=1),
                         dice_hospital=i[i.source == "hospital"].dice.mean(), dice_hospital_sd=i[i.source == "hospital"].dice.std(ddof=1),
                         hd95=i.hd95.mean(), hd95_sd=i.hd95.std(ddof=1), assd=i.assd.mean(), assd_sd=i.assd.std(ddof=1)))
    i = d[d.independent]; pc = i.groupby("case").dice.mean()
    src = i.drop_duplicates("case").set_index("case").source
    L += ["", f"Macro-average Dice across 11 structures: {pc.mean():.3f} ± {pc.std(ddof=1):.3f} "
              f"(OAI {pc[src == 'OAI'].mean():.3f}; hospital {pc[src == 'hospital'].mean():.3f})."]
    print("\n".join(L))
    if not a.dry_run:
        (RES / "v9_7_seg_test_independent.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        pd.DataFrame(rows).to_csv(RES / "v9_7_seg_test_independent.csv", index=False)


if __name__ == "__main__":
    main()

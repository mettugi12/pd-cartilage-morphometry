"""v9.7 — overlap audit: every evaluation set against every set that trained or tuned a model.

Evaluation sets : longitudinal processed (344), primary (151/149), 61 same-visit pairs,
                  35-knee thickness-definition check, segmentation held-out test (12 OAI + 32 hospital).
Training sets   : PD/IW segmentation model (train / val / test, OAI + hospital),
                  comparison network pretraining (590) and fine-tuning (109), each train / val.
Reports same-knee and same-participant overlap. Hospital identifiers are counted, never printed.

Output: ../results/v9_7_overlap_audit.md      Usage: python overlap_audit_v9_7.py [--dry_run] [--n_run N]
"""
from __future__ import annotations
import argparse, json, os, re, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
STUDY = HERE.parent.parent
REPOS = STUDY.parent.parent / "Repos"
IW_GT = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/IW_GT")
HOSP = Path(r"E:/KneeMR/Datasets/SNUH-PD-SAG-13class/2026.05.08 Knee MRI sagittal")
LAE = Path(r"E:/KneeMR/Models/nnUNet_Segmentation/training_data/LAE_training_data/LAE_training_data.zip")


def recon_split(cases, val_split=0.2):
    cases = sorted(cases); np.random.seed(42); idx = np.random.permutation(len(cases))
    n_val = max(1, int(len(cases) * val_split))
    return [cases[i] for i in idx[n_val:]], [cases[i] for i in idx[:n_val]]


def knees(cases):
    return {(int(c.split("_")[0]), "LEFT" if "LEFT" in c.upper() else "RIGHT") for c in cases}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--n_run", type=int)
    a = ap.parse_args()
    sys.path.insert(0, str(REPOS / "knee-mr-seg" / "training"))
    import create_splits as cs
    si = cs.load_split_info()
    L = []
    def say(s=""):
        print(s); L.append(s)

    # ---- segmentation dataset
    oai = sorted({(int(m.group(1)), m.group(2)) for f in os.listdir(IW_GT) for m in [re.match(r"(\d{7})_IW_TSE_(LEFT|RIGHT)", f)] if m})
    def seg_split(k):
        i = f"{k[0]}_{k[1].capitalize()}"
        return "train" if i in si["train"] else "val" if i in si["val"] else "test"
    SEG = {s: {k for k in oai if seg_split(k) == s} for s in ("train", "val", "test")}
    # the folder holds the 160 hospital and 60 OAI images; OAI files are named <pid>_<Side>_0000.nii.gz
    hosp_files = sorted(f for f in os.listdir(HOSP) if f.endswith(".nii.gz") and not re.match(r"9\d{6}_(Left|Right)_", f))
    hid = lambda f: f.split("_")[1]                         # hospital number (second token)
    hcase = lambda f: "_".join(f.split("_")[:2])
    tr_h = {x for x in si["train"] if not x.startswith("9")}; va_h = {x for x in si["val"] if not x.startswith("9")}
    def hsplit(f):
        hit = lambda S: any(x.startswith(f.split("_")[0] + "_") or x.split("_")[0] == f.split("_")[0] for x in S)
        return "train" if hit(tr_h) else "val" if hit(va_h) else "test"
    H = {}
    for f in hosp_files:
        H.setdefault(hsplit(f), set()).add(f)
    say("# v9.7 — overlap audit of evaluation sets against model training sets"); say()
    say("## 1. PD/IW segmentation model: train / validation / held-out test"); say()
    say("| Source | train | validation | test | participants in more than one split |"); say("|---|--:|--:|--:|---|")
    po = {s: {k[0] for k in SEG[s]} for s in SEG}
    say(f"| OAI scans | {len(SEG['train'])} | {len(SEG['val'])} | {len(SEG['test'])} | train∩val {len(po['train'] & po['val'])}, "
        f"train∩test {len(po['train'] & po['test'])}, val∩test {len(po['val'] & po['test'])} |")
    ph = {s: {hid(f) for f in H.get(s, ())} for s in ("train", "val", "test")}
    say(f"| Hospital scans | {len(H.get('train', ()))} | {len(H.get('val', ()))} | {len(H.get('test', ()))} | train∩val {len(ph['train'] & ph['val'])}, "
        f"train∩test {len(ph['train'] & ph['test'])}, val∩test {len(ph['val'] & ph['test'])} |")
    leak_h = sum(1 for f in H.get("test", ()) if hid(f) in (ph["train"] | ph["val"]))
    leak_o = sum(1 for k in SEG["test"] if k[0] in (po["train"] | po["val"]))
    say(); say(f"Hospital files read: {len(hosp_files)}. Split ids in create_splits.py: {len(si['train'])} train, {len(si['val'])} val.")
    say(f"Held-out test scans whose participant also has a scan in training or validation: OAI {leak_o} of {len(SEG['test'])}, "
        f"hospital {leak_h} of {len(H.get('test', ()))}.")

    # ---- comparison network
    meta = json.loads(zipfile.ZipFile(LAE).read("metadata.json").decode("utf-8"))
    inh = sorted(k for k, v in meta.items() if not v.get("is_partial", False)); zib = sorted(k for k, v in meta.items() if v.get("is_partial", False))
    tr11, va11 = recon_split(inh); tr4, va4 = recon_split(list(meta))
    TRAIN = {"segmentation train": SEG["train"], "segmentation validation": SEG["val"], "segmentation test": SEG["test"],
             "network fine-tuning train (in-house)": knees(tr11), "network fine-tuning validation": knees(va11),
             "network pretraining, in-house": knees(inh), "network pretraining, OAI-ZIB": knees(zib)}

    # ---- evaluation sets
    long = pd.read_csv(RES / "v9_7_long_abs.csv")
    p = pd.read_csv(RES / "v9_7_prog_qcpass.csv"); s = pd.read_csv(RES / "v9_7_nonprog_qcpass.csv")          # after quality control, one knee per participant
    prim_p = pd.read_csv(RES / "v9_7_prog_primary.csv"); prim_s = pd.read_csv(RES / "v9_7_nonprog_primary.csv")       # primary longitudinal set
    c61 = pd.read_csv(STUDY / "v9.5" / "results" / "v9_4b_cs61_regional.csv")
    z35 = pd.read_csv(STUDY / "v9.3" / "results" / "v9_3_zib_mindist_pd.csv")
    ks = lambda d: set(zip(d.pid.astype(int), d.side))
    allseg_k = SEG["train"] | SEG["val"] | SEG["test"]
    maps = {k for k in ks(c61) if k not in allseg_k}                                                           # same-visit knees whose PD/IW scan is not a labeled scan
    NP, NS = f"progressors after quality control ({len(p)})", f"stable knees after quality control ({len(s)})"
    EVAL = {f"longitudinal, processed ({len(long)})": ks(long), NP: ks(p), NS: ks(s),
            "same-visit pairs (61)": ks(c61), "thickness-definition check (35)": ks(z35),
            "segmentation test, OAI (12)": SEG["test"],
            f"primary longitudinal set, progressors ({len(prim_p)})": ks(prim_p), f"primary longitudinal set, stable knees ({len(prim_s)})": ks(prim_s),
            f"thickness maps ({len(maps)})": maps}
    iv = pd.read_csv(RES / "v9_7_sparse_input_heldout.csv")          # public manual DESS segmentations used to validate the interpolation
    iv = iv[(iv.cond == "every4") & (iv.set == "zib_unseen") & iv.dense_cMF.notna()]
    EVAL[f"interpolation validation, public segmentations ({len(iv)})"] = ks(iv)
    say(); say("## 2. Evaluation sets against training sets (same knee / same participant)"); say()
    say("| Evaluation set | " + " | ".join(TRAIN) + " |"); say("|---|" + "--:|" * len(TRAIN))
    for en, E in EVAL.items():
        row = []
        for tn, T in TRAIN.items():
            if en.startswith("segmentation test") and tn == "segmentation test":
                row.append("—"); continue
            pk = len(E & T); pp = len({k[0] for k in E} & {k[0] for k in T})
            row.append(f"{pk} / {pp}")
        say(f"| {en} | " + " | ".join(row) + " |")
    # independent held-out test scans (participant has no scan in training or validation): OAI knees + hospital scans
    devp_o = po["train"] | po["val"]; devp_h = ph["train"] | ph["val"]
    ind_o = {k for k in SEG["test"] if k[0] not in devp_o}; ind_h = {f for f in H.get("test", ()) if hid(f) not in devp_h}
    row = []
    for tn, T in TRAIN.items():
        if tn == "segmentation test":
            row.append("—"); continue
        pk = len(ind_o & T); pp_ = len({k[0] for k in ind_o} & {k[0] for k in T})
        if tn.startswith("segmentation"):
            pp_ += len({hid(f) for f in ind_h} & ph["train" if tn.endswith("train") else "val"])
        row.append(f"{pk} / {pp_}")
    say(f"| segmentation test, independent ({len(ind_o) + len(ind_h)}: {len(ind_o)} OAI, {len(ind_h)} hospital) | " + " | ".join(row) + " |")
    say(); say("## 3. Evaluation sets against each other (same knee / same participant)"); say()
    names = list(EVAL)
    say("| | " + " | ".join(names) + " |"); say("|---|" + "--:|" * len(names))
    for a_ in names:
        say(f"| {a_} | " + " | ".join("—" if a_ == b_ else f"{len(EVAL[a_] & EVAL[b_])} / {len({k[0] for k in EVAL[a_]} & {k[0] for k in EVAL[b_]})}" for b_ in names) + " |")
    allseg = SEG["train"] | SEG["val"] | SEG["test"]; segp = {k[0] for k in allseg}
    say(); say("## 4. Knees to list"); say()
    for en in (NP, NS, "same-visit pairs (61)", "thickness-definition check (35)"):
        hit = sorted(k for k in EVAL[en] if k[0] in segp)
        say(f"- {en}, participant in the segmentation dataset: {len(hit)} — " + ", ".join(
            f"{k[0]}_{k[1]} ({'same knee: ' + seg_split(k) if k in allseg else 'other knee: ' + '/'.join(sorted({seg_split(q) for q in allseg if q[0] == k[0]}))})" for k in hit))
    clean = lambda d: d[~d.pid.isin(segp)]
    pool = {k[0] for k in knees(list(meta))}
    say(); say("## 5. Set sizes under each exclusion (progressors / stable)"); say()
    say(f"- after quality control, one knee per participant within each arm: {len(p)} / {len(s)}")
    say(f"- primary longitudinal set: {len(prim_p)} / {len(prim_s)}")
    say(f"- without segmentation-dataset participants: {len(clean(p))} / {len(clean(s))}")
    say(f"- without network-training participants (either stage): {len(p[~p.pid.isin(pool)])} / {len(s[~s.pid.isin(pool)])}")
    say(f"- without both: {len(clean(p)[~clean(p).pid.isin(pool)])} / {len(clean(s)[~clean(s).pid.isin(pool)])}")
    if a.dry_run:
        print("[dry_run] nothing written"); return
    (RES / "v9_7_overlap_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("[ok] v9_7_overlap_audit.md")


if __name__ == "__main__":
    main()

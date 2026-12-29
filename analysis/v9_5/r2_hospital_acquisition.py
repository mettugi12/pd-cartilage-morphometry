"""R2 (Sci Rep revision) — B1: acquisition parameters of the 160 hospital PD/IW scans used for
segmentation development and testing (Reviewer 1, point 11).

Each hospital NIfTI (E:/KneeMR/Datasets/SNUH-PD-SAG-13class/2026.05.08 Knee MRI sagittal) is matched
to its DICOM series in the local SNUH MRI database (series_index.csv: same participant, sagittal,
same number of sections and matrix; ties broken by series description and study date), and one
DICOM header of that series is read for the parameters the index does not hold (flip angle, echo
train length, pixel bandwidth, fat-suppression fields).

Outputs
  ../results/r2_hospital_acquisition.md   aggregate table only (no identifiers)
  E:/KneeMR/Studies/PD-vs-DESS/v9.5/r2/r2_hospital_acquisition_per_scan.csv   per scan, with hospital
      identifiers: stays on E:/, never in the repository.

Usage: python r2_hospital_acquisition.py [--dry_run] [--n_run N]
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
NII = Path(r"E:/KneeMR/Datasets/SNUH-PD-SAG-13class/2026.05.08 Knee MRI sagittal")
DB = Path(r"E:/KneeMR/Datasets/SNUH-MRI")
SCRATCH = Path(r"E:/KneeMR/Studies/PD-vs-DESS/v9.5/r2")
NAME_RE = re.compile(r"(\d{4})_(\d{8})_(?:(Lt|Rt)_)?(.*?)(?:_(\d{8}))?(?:_0000)?(?:_[A-Z0-9]{4})?(?:_\d)?\.nii\.gz$")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def find_header(folder: Path, series_uid: str):
    """First readable DICOM of the series under the study folder."""
    for root, _, files in os.walk(folder):
        for f in files:
            try:
                ds = pydicom.dcmread(os.path.join(root, f), stop_before_pixels=True, force=True)
            except Exception:  # noqa: BLE001
                continue
            if str(getattr(ds, "SeriesInstanceUID", "")) == series_uid:
                return ds
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--n_run", type=int, default=None)
    a = ap.parse_args()
    si = pd.read_csv(DB / "study_index.csv", dtype=str, encoding="utf-8-sig")
    se = pd.read_csv(DB / "series_index.csv", dtype=str, encoding="utf-8-sig")
    se["n_files"] = pd.to_numeric(se.n_files, errors="coerce")
    files = sorted(f for f in os.listdir(NII) if f.endswith(".nii.gz") and NAME_RE.match(f))
    if a.n_run:
        files = files[: a.n_run]
    rows, unmatched = [], []
    for f in files:
        _, pid, side, desc, date = NAME_RE.match(f).groups()
        shp = nib.load(NII / f).shape
        folders = set(si[(si.pid == pid) & (si.has_dicom.str.lower() == "true")].folder.dropna())
        for extra in si[si.pid == pid].other_folders.dropna():
            folders |= {x.strip() for x in re.split(r"[;|,]", extra) if x.strip()}
        cand = se[se.folder.isin(folders) & (se.plane == "SAG")].copy()
        cand["m_n"] = cand.n_files == shp[2]
        cand["m_mat"] = (pd.to_numeric(cand.rows, errors="coerce").isin(shp[:2])) & (pd.to_numeric(cand.cols, errors="coerce").isin(shp[:2]))
        nd = norm(desc)   # file names truncate long descriptions, so a prefix counts as a match
        cand["m_desc"] = cand.series_description.map(lambda x: len(nd) >= 6 and (norm(x).startswith(nd) or nd.startswith(norm(x))))
        cand["m_date"] = cand.study_uid.str.contains(date) if date else False
        cand["score"] = 4 * cand.m_desc + 2 * cand.m_n + 2 * cand.m_mat + cand.m_date
        cand = cand.sort_values("score", ascending=False)
        if not len(cand) or not cand.iloc[0].m_desc or not (cand.iloc[0].m_n and cand.iloc[0].m_mat):
            unmatched.append(f); continue
        s = cand.iloc[0]
        ds = find_header(DB / s.folder, s.series_uid)
        g = (lambda k: getattr(ds, k, None)) if ds is not None else (lambda k: None)
        rows.append(dict(file=f, pid=pid, side=side, folder=s.folder, series_description=s.series_description,
                         match_desc=bool(s.m_desc), match_n=bool(s.m_n), match_matrix=bool(s.m_mat),
                         manufacturer=str(s.manufacturer), model=str(s.model), field_strength=float(s.field_strength),
                         tr=float(s.tr), te=float(s.te), slice_thickness=float(s.slice_thickness),
                         spacing_between_slices=pd.to_numeric(s.spacing_between_slices, errors="coerce"),
                         pixel_spacing=float(str(s.pixel_spacing).split("\\")[0]), rows=int(s.rows), cols=int(s.cols), n_sections=int(s.n_files),
                         flip_angle=g("FlipAngle"), echo_train_length=g("EchoTrainLength"), pixel_bandwidth=g("PixelBandwidth"),
                         scanning_sequence=str(g("ScanningSequence")), sequence_variant=str(g("SequenceVariant")),
                         scan_options=str(g("ScanOptions")), sequence_name=str(g("SequenceName") or g("PulseSequenceName") or ""),
                         acquisition_type=str(g("MRAcquisitionType")), header_read=ds is not None))
        print(f"  {len(rows):3d} {f[:44]:44s} -> {s.series_description} | {s.manufacturer} {s.model} {s.field_strength}T "
              f"TR {float(s.tr):.0f} TE {float(s.te):.0f} FA {g('FlipAngle')} ETL {g('EchoTrainLength')}", flush=True)
    d = pd.DataFrame(rows)
    for c in ("flip_angle", "echo_train_length", "pixel_bandwidth"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["vendor"] = d.manufacturer.str.upper().map(lambda m: "GE" if "GE" in m else "Siemens" if "SIEMENS" in m else "Philips" if "PHILIPS" in m else m)
    d["fat_suppression"] = np.select(
        [d.series_description.str.contains("SPAIR", case=False), d.series_description.str.contains("SPIR", case=False),
         d.series_description.str.contains(r"FS|fat|FAT SAT", case=False) | d.scan_options.str.contains("FS|SFS|FAT", case=False)],
        ["SPAIR", "SPIR", "spectral fat saturation"], default="not identified in header")

    def rng(x, nd=0):
        x = x.dropna()
        return "—" if not len(x) else f"{x.median():.{nd}f} ({x.min():.{nd}f}–{x.max():.{nd}f})"

    L = ["# R2 — acquisition parameters of the hospital PD/IW scans (segmentation development and test)", "",
         f"{len(files)} hospital scans in the dataset; {len(d)} matched to a DICOM series ({int(d.header_read.sum())} headers read); {len(unmatched)} unmatched.",
         f"Match quality: description {int(d.match_desc.sum())}, number of sections {int(d.match_n.sum())}, matrix {int(d.match_matrix.sum())} of {len(d)}.", "",
         "Values are median (range).", "",
         "| Vendor | Field | Scanner models | n | TR (ms) | TE (ms) | Flip angle (°) | Echo train length | Pixel bandwidth (Hz) | In-plane pixel (mm) | Section thickness (mm) | Sections | Fat suppression |",
         "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|"]
    for (v, fs), g in d.groupby(["vendor", "field_strength"]):
        models = ", ".join(f"{k} ({n})" for k, n in g.model.value_counts().items())
        fat = ", ".join(f"{k} {n}" for k, n in g.fat_suppression.value_counts().items())
        L.append(f"| {v} | {fs:g} T | {models} | {len(g)} | {rng(g.tr)} | {rng(g.te)} | {rng(g.flip_angle)} | {rng(g.echo_train_length)} | "
                 f"{rng(g.pixel_bandwidth)} | {rng(g.pixel_spacing, 2)} | {rng(g.slice_thickness, 1)} | {rng(g.n_sections)} | {fat} |")
    L += [f"| All |  |  | {len(d)} | {rng(d.tr)} | {rng(d.te)} | {rng(d.flip_angle)} | {rng(d.echo_train_length)} | {rng(d.pixel_bandwidth)} | "
          f"{rng(d.pixel_spacing, 2)} | {rng(d.slice_thickness, 1)} | {rng(d.n_sections)} |  |", "",
          f"Acquisition type: {d.acquisition_type.value_counts().to_dict()}; scanning sequence: {d.scanning_sequence.value_counts().to_dict()}.",
          f"Field strength: {d.field_strength.value_counts().to_dict()}; vendor: {d.vendor.value_counts().to_dict()}; participants: {d.pid.nunique()}."]
    print("\n".join(L))
    if unmatched:
        print("unmatched:", unmatched)
    if a.dry_run:
        print("[dry_run] nothing written"); return
    SCRATCH.mkdir(parents=True, exist_ok=True)
    d.to_csv(SCRATCH / "r2_hospital_acquisition_per_scan.csv", index=False, encoding="utf-8-sig")
    (RES / "r2_hospital_acquisition.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", RES / "r2_hospital_acquisition.md")


if __name__ == "__main__":
    main()

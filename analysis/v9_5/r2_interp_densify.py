"""R2 (Sci Rep revision) — conventional through-plane densification, as a drop-in replacement for
the depth super-resolution network (ablation A3 of R2_revision_plan.md).

`install(method)` replaces `cartilage_morphometry.pipeline.densify_pd_with_recon`, so every later
step (cleanup, meshing, thickness, regions, registration, follow-up handling) is the unchanged
pipeline. The output grid is the one the network produces: native in-plane grid, four output
sections per acquired section (through-plane spacing / 4), acquired sections kept at every
fourth position.

Methods
  sdf : shape-based interpolation (Raya & Udupa 1990). For each section the in-plane signed
        distance (mm) of (a) the bone and (b) bone + its cartilage is computed and linearly
        interpolated between neighbouring sections; cartilage = interpolated (b) minus
        interpolated (a). Interpolating the union keeps a cartilage layer that is thinner than
        its displacement between sections, which interpolating the cartilage label alone loses.
  nn  : nearest-section replication (each acquired section fills its own slab). No interpolation.

No trained model and no DESS data are involved in either method.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

FACTOR = 4
CAP_MM = 10.0
LABEL = {"femur_bone": 2, "tibia_bone": 3, "femur_cart": 5, "tibia_cart": 6}   # native 11-class label ids


def _sdf2d(mask2d: np.ndarray, sampling) -> np.ndarray:
    """In-plane signed distance (mm), positive inside; an empty section is -CAP everywhere."""
    if not mask2d.any():
        return np.full(mask2d.shape, -CAP_MM, dtype=np.float32)
    if mask2d.all():
        return np.full(mask2d.shape, CAP_MM, dtype=np.float32)
    d = distance_transform_edt(mask2d, sampling=sampling) - distance_transform_edt(~mask2d, sampling=sampling)
    return np.clip(d, -CAP_MM, CAP_MM).astype(np.float32)


def _interp_sdf(mask: np.ndarray, sampling) -> np.ndarray:
    """mask (H, W, D) bool -> (H, W, D*FACTOR) bool by linear interpolation of per-section signed distance."""
    H, W, D = mask.shape
    out = np.zeros((H, W, D * FACTOR), dtype=bool)
    prev = _sdf2d(mask[:, :, 0], sampling)
    for i in range(D):
        out[:, :, i * FACTOR] = mask[:, :, i]                      # acquired section kept as is
        if i + 1 < D:
            nxt = _sdf2d(mask[:, :, i + 1], sampling)
            for k in range(1, FACTOR):
                a = k / FACTOR
                out[:, :, i * FACTOR + k] = ((1 - a) * prev + a * nxt) > 0
            prev = nxt
        else:                                                      # beyond the last section: half a slab
            for k in range(1, FACTOR // 2 + 1):
                out[:, :, i * FACTOR + k] = mask[:, :, i]
    return out


def _interp_nn(mask: np.ndarray) -> np.ndarray:
    D = mask.shape[2]
    src = np.clip(np.rint(np.arange(D * FACTOR) / FACTOR).astype(int), 0, D - 1)
    return mask[:, :, src]


def densify(seg: np.ndarray, spacing, bone_name: str, method: str = "sdf"):
    """seg (H, W, D) native label map -> (bone_mask, cart_mask, new_spacing), as densify_pd_with_recon."""
    bone = seg == LABEL[f"{bone_name}_bone"]
    cart = seg == LABEL[f"{bone_name}_cart"]
    new_spacing = (spacing[0], spacing[1], spacing[2] / FACTOR)
    if method == "nn":
        return _interp_nn(bone), _interp_nn(cart), new_spacing
    if method != "sdf":
        raise ValueError(method)
    samp = (spacing[0], spacing[1])
    bone_d = _interp_sdf(bone, samp)
    union_d = _interp_sdf(bone | cart, samp)
    cart_d = union_d & ~bone_d
    for i in range(seg.shape[2]):                                   # acquired sections: the label itself
        cart_d[:, :, i * FACTOR] = cart[:, :, i]
    return bone_d, cart_d, new_spacing


def install(method: str = "sdf"):
    """Patch the library so that PD/IW label volumes are densified by `method` instead of the network."""
    from cartilage_morphometry import pipeline as _pipeline

    def _densify(seg, spacing, bone_name, cache_key=None):
        return densify(seg, spacing, bone_name, method)

    _pipeline.densify_pd_with_recon = _densify
    print(f"[r2] densify_pd_with_recon replaced by conventional interpolation: {method}", flush=True)
    return _pipeline

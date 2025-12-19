"""
contamination_scoring.py
========================

This module provides a set of utilities to detect and quantify
surface contamination (e.g., stains) on circular wafers or similar
objects. In addition to the traditional blob-based measurements and
grading, it includes a sophisticated color heatmap rendering that
visualizes contamination intensity over the evaluation region. The
heatmap is based on a robust Z-score representation of the local
contrast, with intensity normalized by a high-percentile cap to avoid
over-saturation.

Main functions:

* ``segment_contamination`` – Extract key masks (wafer, evaluation, rim)
  and compute the difference image, robust Z-score, contamination mask,
  and an 8-bit strength map for heatmap rendering.

* ``measure_features`` – Compute contamination area, maximum blob size,
  center bias, and contrast statistics from the segmentation result.

* ``score_features`` – Aggregate measured features into a contamination
  score and grade based on configurable weights and thresholds.

* ``draw_overlay`` – Draw detected contours, wafer circles and
  evaluation regions on top of the original image, optionally
  incorporating the heatmap.

* ``score_contamination`` – High-level entry point that ties together
  segmentation, measurement, scoring, and optional overlay/heatmap
  generation.

The detection pipeline supports automatic wafer circle detection,
background leveling, polarity selection, mid-band enhancement via
Difference-of-Gaussians (DoG), hysteresis thresholding with robust
statistics, morphological cleaning, and removal of rim-only detections.

Parameters controlling this behavior are encapsulated in the
``ContamParams`` dataclass. Users can adjust thresholds, weights,
morphology sizes, and heatmap options via these parameters.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import cv2


# ----------------------------- Parameters ------------------------------------
@dataclass
class ContamParams:
    """Configuration parameters for contamination detection and scoring."""
    # ----- Earth-style rendering (weather-globe look) -----
    render_style: str = "flat"              # "flat" | "earth"
    earth_bg_bgr: Tuple[int,int,int] = (12, 13, 20)
    earth_vignette_strength: float = 0.35   # 0~1 (가장자리 암부)
    earth_light_dir: Tuple[float,float] = (-0.35, -0.60)  # (x,y) 방향
    show_colorbar: bool = True
    colorbar_height_px: int = 220
    colorbar_label: str = "Z (relative)"
    # Geometry / calibration
    mm_per_px: float = 0.107  # camera scale (mm per pixel)

    # Wafer circle detection
    use_auto_wafer_circle: bool = True  # auto find circular wafer

    # Evaluation ROI (rim/center glare suppression)
    eval_rim_ratio: float = 0.92  # evaluation radius = 0.92*R (ignore outer rim)
    center_exclude_ratio: float = 0.00  # exclude center glare area (0.08~0.12 if needed)

    # Background leveling (illumination correction)
    bg_sigma: float = 31.0  # Gaussian sigma (pixels)

    # Polarity
    # "dark"=detect darker-than-bg stains (default), "bright"=brighter, "abs"=both,
    # "auto"=choose automatically based on mean brightness
    diff_mode: str = "dark"

    # Mid-band enhancement (hole pattern suppression): Difference-of-Gaussians
    use_dog: bool = True
    dog_sigma_small_px: Optional[float] = None  # None => auto from image size
    dog_sigma_large_px: Optional[float] = None  # None => auto from image size

    # Robust Z-score thresholds (hysteresis)
    z_thresh_high: float = 6.0
    z_thresh_low: float = 4.5

    # Morphology / noise control (expressed in *millimetres*)
    #
    # The default values here are tuned for perforated wafers where a dense
    # pattern of tiny holes can trigger spurious detections.  We increase the
    # minimum defect diameter and the opening kernel to suppress such periodic
    # patterns, while disabling closing by default to avoid merging adjacent
    # holes into large blobs.  These values may be adjusted for other
    # substrates or imaging conditions.
    min_defect_d_mm: float = 3.0  # remove blobs smaller than this diameter
    close_k_mm: float = 0.0  # closing radius (fills small holes) – disabled by default
    open_k_mm: float = 1.0  # opening radius (removes tiny specks and periodic holes)

    # Rim belt removal criteria (discard if detections occur only in the outer rim).
    #
    # Increasing ``rim_ignore_ratio`` tightens the belt considered as the rim,
    # and raising ``rim_dominance_frac`` makes it more likely for blobs that
    # reside predominantly in this belt to be classified as benign.  These
    # adjustments help mitigate false positives caused by illumination
    # vignetting or edge effects.
    rim_ignore_ratio: float = 0.93  # rim region spans 0.93R..R
    rim_dominance_frac: float = 0.80  # drop blobs if ≥80% of their area lies in the rim

    # Score normalization caps (mapped to 0..100)
    cap_area_pct: float = 5.0
    cap_max_blob_pct: float = 2.0
    cap_z95: float = 8.0

    # Center bias (penalize center contamination)
    inner_ratio_for_bias: float = 0.6

    # Weights for composite score (should sum ~1.0)
    w_area: float = 0.50
    w_center_bias: float = 0.20
    w_max_blob: float = 0.15
    w_contrast: float = 0.15

    # A-guard (force grade A if extremely low contamination or rim-only)
    force_A_area_pct: float = 0.30  # if contamination area ≤ 0.30% of eval area, force A

    # -------------------- Heatmap rendering options -------------------------
    enable_heatmap: bool = True  # whether to produce heatmap outputs
    heat_alpha: float = 0.55  # blending factor (0..1) for overlay
    heat_colormap: str = "turbo"  # "turbo"|"magma"|"inferno"|"viridis"|"jet" (fallback)
    heat_quantile: float = 98.0  # percentile used to cap Z map when normalizing heatmap
    heat_clip_min_z: float = 0.0  # lower bound for Z when normalizing heatmap
    heat_mask_mode: str = "eval"  # "detected" | "eval" | "wafer"
    # detected: only highlight detected blob pixels; eval: entire evaluation ROI;
    # wafer: entire wafer area


# ----------------------------- Utilities -------------------------------------
def _ensure_uint8(gray: np.ndarray) -> np.ndarray:
    """Ensure an image is uint8 by scaling linearly based on its min/max."""
    if gray.dtype == np.uint8:
        return gray
    g = gray.astype(np.float32)
    g -= g.min()
    rng = float(g.max() - g.min()) or 1.0
    return np.clip((g / rng) * 255.0, 0, 255).astype(np.uint8)


def _auto_wafer_circle(gray: np.ndarray) -> Tuple[int, int, int]:
    """Find a circular wafer in a bright-on-dark context using threshold and contours.

    If detection fails, returns a circle at the image center with radius 45% of
    the shorter dimension.
    """
    _thr, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # ensure wafer is white
    if np.sum(th == 255) < np.sum(th == 0):
        th = cv2.bitwise_not(th)
    # median blur to remove noise
    th = cv2.medianBlur(th, 7)
    # morphological closing to connect fragmented edges
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)

    found = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = found[0] if len(found) == 2 else found[1]
    if not cnts:
        h, w = gray.shape[:2]
        r = int(0.45 * min(h, w))
        return (w // 2, h // 2, r)

    # use largest contour and check circularity
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perim = cv2.arcLength(c, True) + 1e-6
    circularity = (4.0 * np.pi * area) / (perim * perim)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    cx, cy, r = int(cx), int(cy), int(r)
    # shrink radius if contour is elongated
    if circularity < 0.6:
        r = int(0.90 * r)
    return cx, cy, max(1, r)


def _disk_mask(shape: Tuple[int, int], cx: int, cy: int, r: int) -> np.ndarray:
    """Return a binary mask of a filled disk with center (cx, cy) and radius r."""
    H, W = shape[:2]
    Y, X = np.ogrid[:H, :W]
    m = ((X - cx) ** 2 + (Y - cy) ** 2) <= (r * r)
    return (m.astype(np.uint8) * 255)


def _ring_mask(shape: Tuple[int, int], cx: int, cy: int, r_in: int, r_out: int) -> np.ndarray:
    """Return a binary mask of the annulus between radii r_in and r_out."""
    H, W = shape[:2]
    Y, X = np.ogrid[:H, :W]
    d2 = (X - cx) ** 2 + (Y - cy) ** 2
    m = (d2 >= (r_in * r_in)) & (d2 <= (r_out * r_out))
    return (m.astype(np.uint8) * 255)


def _mm_to_px(mm: float, mm_per_px: float) -> int:
    """Convert millimetres to pixels (rounded, minimum 1)."""
    return max(1, int(round(mm / mm_per_px)))


def _kernel_from_radius_px(r_px: int) -> np.ndarray:
    """Generate an elliptical structuring element from a pixel radius."""
    k = max(1, 2 * int(r_px) + 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _robust_z(img: np.ndarray, wafer_mask: np.ndarray) -> np.ndarray:
    """Compute a robust Z-score (median/MAD) of image intensities inside wafer_mask."""
    vals = img[wafer_mask > 0].astype(np.float32)
    if vals.size == 0:
        return np.zeros_like(img, dtype=np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = max(1.0, 1.4826 * mad)  # avoid division by zero
    z = (img.astype(np.float32) - med) / scale
    return np.abs(z)


def _hysteresis(z: np.ndarray, high: float, low: float, roi_mask: np.ndarray) -> np.ndarray:
    """Apply hysteresis thresholding (Canny-style) on a Z-score map within roi_mask."""
    seeds = (z >= high) & (roi_mask > 0)
    grow = (z >= low) & (roi_mask > 0)
    out = np.zeros_like(z, dtype=np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    cur = seeds.astype(np.uint8)
    for _ in range(6):
        out |= cur
        cur = cv2.dilate(cur, kernel, iterations=1)
        cur = (cur.astype(bool) & grow).astype(np.uint8)
        if not np.any(cur):
            break
    return (out * 255)


def _auto_polarity(gray: np.ndarray) -> str:
    """Select polarity automatically: if bright background, detect dark stains, else bright."""
    mean = float(np.mean(gray)) / 255.0
    return "dark" if mean >= 0.5 else "bright"


def _dog(img: np.ndarray, s_small: float, s_large: float) -> np.ndarray:
    """Compute positive half-wave of Difference-of-Gaussians for mid-band enhancement."""
    g1 = cv2.GaussianBlur(img, (0, 0), s_small)
    g2 = cv2.GaussianBlur(img, (0, 0), s_large)
    dog = cv2.subtract(g2, g1) if s_large > s_small else cv2.subtract(g1, g2)
    return np.maximum(dog.astype(np.float32), 0.0)


def _select_colormap_code(name: str) -> int:
    """Map a colormap name to an OpenCV colormap code, with fallback to JET."""
    name = (name or "").strip().lower()
    cmap_map = {
        "turbo": getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET),
        "magma": getattr(cv2, "COLORMAP_MAGMA", cv2.COLORMAP_JET),
        "inferno": getattr(cv2, "COLORMAP_INFERNO", cv2.COLORMAP_JET),
        "viridis": getattr(cv2, "COLORMAP_VIRIDIS", cv2.COLORMAP_JET),
        "jet": cv2.COLORMAP_JET,
    }
    return cmap_map.get(name, getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET))


def _normalize_to_u8(z_map: np.ndarray, mask: np.ndarray, q: float, z_min: float) -> np.ndarray:
    """Normalize a Z-score map to 0–255 based on percentile clipping within a mask."""
    roi_vals = z_map[mask > 0].astype(np.float32)
    if roi_vals.size == 0:
        return np.zeros_like(z_map, dtype=np.uint8)
    cap = float(np.percentile(roi_vals, np.clip(q, 50.0, 100.0)))
    cap = max(cap, z_min + 1e-6)
    norm = (np.clip(z_map - z_min, 0, cap - z_min) / (cap - z_min)) * 255.0
    return norm.astype(np.uint8)

def _compose_heatmap_safe(
    seg: Dict[str, Any], base_bgr: np.ndarray, p: ContamParams
) -> Tuple[Tuple[np.ndarray, np.ndarray], Optional[np.ndarray]]:
    """Return ((heatmap_bgr, overlay_bgr), colorbar_bgr_or_None)."""

    # 어떤 영역을 칠할지 선택
    paint_mask = {
        "detected": seg["mask"],
        "wafer":    seg["wafer_mask"],
        "eval":     seg["eval_mask"],
    }.get(p.heat_mask_mode, seg["eval_mask"])

    if p.render_style.lower() == "earth":
        # earth 렌더러는 너가 이미 정의한 _compose_heatmap_earth 를 사용
        heatmap_bgr, overlay_bgr, colorbar_bgr = _compose_heatmap_earth(
            seg["strength_u8"], seg["wafer_circle"], paint_mask, p
        )
        return (heatmap_bgr, overlay_bgr), colorbar_bgr   # 밖엔 2개만
    else:
        # flat 렌더는 기존 _compose_heatmap (flat 시그니처)을 그대로 사용
        return _compose_heatmap(
            seg["strength_u8"], base_bgr, seg["eval_mask"], p
        ), None


def segment_contamination(
    bgr: np.ndarray,
    clean_ref_bgr: Optional[np.ndarray],
    wafer_circle: Optional[Tuple[int, int, int]],
    p: ContamParams,
) -> Dict[str, Any]:
    """Segment contamination regions and compute auxiliary maps.

    Parameters
    ----------
    bgr : np.ndarray
        Input image in BGR or grayscale format.
    clean_ref_bgr : Optional[np.ndarray]
        Optional clean reference image of the same size. If provided, the
        difference from the reference will be used to suppress fixed pattern
        noise.
    wafer_circle : Optional[Tuple[int,int,int]]
        Manual specification of wafer circle (cx, cy, r). If None and
        ``use_auto_wafer_circle`` is True, it will be detected automatically.
    p : ContamParams
        Detection parameters.

    Returns
    -------
    Dict[str, Any]
        A dictionary containing:
        - gray: grayscale image
        - diff: difference image (polarity applied)
        - z: robust Z-score map
        - mask: binary contamination mask
        - wafer_mask: full wafer mask
        - eval_mask: evaluation ROI mask
        - rim_belt_mask: rim belt mask
        - wafer_circle: (cx, cy, r)
        - eval_r: evaluation radius in pixels
        - strength_u8: 0–255 heatmap intensity map
        - flags: metadata such as rim_only and diff_mode
    """
    # grayscale conversion
    gray = _ensure_uint8(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr)

    # wafer circle detection and masks
    if wafer_circle is None and p.use_auto_wafer_circle:
        cx, cy, r = _auto_wafer_circle(gray)
    elif wafer_circle is not None:
        cx, cy, r = wafer_circle
    else:
        H, W = gray.shape[:2]
        cx, cy, r = W // 2, H // 2, int(0.45 * min(H, W))
    wafer_mask = _disk_mask(gray.shape, cx, cy, r)

    # evaluation mask: shrink by eval_rim_ratio, optionally remove center
    r_eval = int(max(1, p.eval_rim_ratio * r))
    eval_mask = _disk_mask(gray.shape, cx, cy, r_eval)
    if p.center_exclude_ratio > 0.0:
        r_center = int(max(1, p.center_exclude_ratio * r))
        center_mask = _disk_mask(gray.shape, cx, cy, r_center)
        eval_mask = cv2.subtract(eval_mask, center_mask)

    # rim belt mask for later removal of rim-only blobs
    rim_belt = _ring_mask(gray.shape, cx, cy,
                          int(p.rim_ignore_ratio * r), r)

    # illumination leveling: subtract blurred background
    bg = cv2.GaussianBlur(gray, (0, 0), p.bg_sigma)

    # determine polarity
    mode = p.diff_mode.lower()
    if mode == "auto":
        mode = _auto_polarity(gray)

    if mode == "bright":
        diff = cv2.subtract(gray, bg)
    elif mode == "abs":
        diff = cv2.absdiff(gray, bg)
    else:  # "dark" default
        diff = cv2.subtract(bg, gray)

    # optional clean reference blending
    if clean_ref_bgr is not None and clean_ref_bgr.shape[:2] == gray.shape:
        refg = _ensure_uint8(cv2.cvtColor(clean_ref_bgr, cv2.COLOR_BGR2GRAY)
                             if clean_ref_bgr.ndim == 3 else clean_ref_bgr)
        ref_bg = cv2.GaussianBlur(refg, (0, 0), p.bg_sigma)
        if mode == "bright":
            ref_diff = cv2.subtract(refg, ref_bg)
        elif mode == "abs":
            ref_diff = cv2.absdiff(refg, ref_bg)
        else:
            ref_diff = cv2.subtract(ref_bg, refg)
        diff = cv2.absdiff(diff, ref_diff)

    # mid-band enhancement via DoG to suppress periodic patterns
    if p.use_dog:
        H, W = gray.shape[:2]
        D = float(min(H, W))
        s_small = p.dog_sigma_small_px if p.dog_sigma_small_px else max(1.0, 0.004 * D)
        s_large = p.dog_sigma_large_px if p.dog_sigma_large_px else max(2.0, 0.028 * D)
        dog = _dog(diff, s_small, s_large)
        # light blurring to reduce pepper noise
        diff_for_z = cv2.GaussianBlur(dog, (0, 0), 1.2)
    else:
        diff_for_z = cv2.GaussianBlur(diff, (0, 0), 1.2)

    # robust Z-score and hysteresis thresholding
    z = _robust_z(_ensure_uint8(diff_for_z), eval_mask)
    mask = _hysteresis(z, p.z_thresh_high, p.z_thresh_low, eval_mask)

    # morphological cleaning: closing then opening
    r_close_px = _mm_to_px(p.close_k_mm, p.mm_per_px)
    r_open_px = _mm_to_px(p.open_k_mm, p.mm_per_px)
    if r_close_px > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel_from_radius_px(r_close_px))
    if r_open_px > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel_from_radius_px(r_open_px))

    # remove tiny blobs below minimum defect diameter
    d_px = _mm_to_px(p.min_defect_d_mm, p.mm_per_px)
    min_area_px = int(np.pi * (max(1, d_px) / 2.0) ** 2)
    if min_area_px > 1:
        num, labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
        keep = np.zeros_like(mask)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= min_area_px:
                keep[labels == i] = 255
        mask = keep

    # remove rim-dominant components
    rim_only = False
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num > 1:
        belt = (rim_belt > 0)
        keep = np.zeros_like(mask)
        rim_cnt = 0
        for i in range(1, num):
            comp = (labels == i)
            if comp.sum() == 0:
                continue
            frac_in_belt = float((comp & belt).sum()) / float(comp.sum())
            if frac_in_belt >= p.rim_dominance_frac:
                rim_cnt += 1
                continue  # drop rim-dominant blobs
            keep[comp] = 255
        if rim_cnt > 0:
            rim_only = (keep.sum() == 0)
        mask = keep

    # compute strength map for heatmap
    # choose region-of-interest for normalization: detected/eval/wafer
    if p.heat_mask_mode == "detected":
        heat_roi = mask
    elif p.heat_mask_mode == "wafer":
        heat_roi = wafer_mask
    else:
        heat_roi = eval_mask
    strength_u8 = _normalize_to_u8(z, heat_roi, p.heat_quantile, p.heat_clip_min_z)
    # zero outside evaluation mask to avoid noise
    strength_u8 = cv2.bitwise_and(strength_u8, eval_mask)

    return dict(
        gray=gray,
        diff=diff,
        z=z,
        mask=mask,
        wafer_mask=wafer_mask,
        eval_mask=eval_mask,
        rim_belt_mask=rim_belt,
        wafer_circle=(cx, cy, r),
        eval_r=r_eval,
        strength_u8=strength_u8,
        flags=dict(rim_only=rim_only, diff_mode=mode),
    )


def measure_features(seg: Dict[str, Any], p: ContamParams) -> Dict[str, float]:
    """Measure contamination features from segmentation result."""
    mask = seg["mask"]
    z = seg["z"]
    wafer_mask = seg["wafer_mask"]
    eval_mask = seg["eval_mask"]
    cx, cy, r = seg["wafer_circle"]

    wafer_area = int(np.sum(wafer_mask > 0))
    eval_area = int(np.sum(eval_mask > 0))
    contam_area = int(np.sum(mask > 0))
    area_pct = 100.0 * contam_area / max(1, eval_area)

    # blobs statistics
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    blob_areas: List[int] = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num)]
    max_blob = max(blob_areas) if blob_areas else 0
    max_blob_pct = 100.0 * max_blob / max(1, eval_area)
    blob_count = float(len(blob_areas))

    # center bias: fraction of contamination area inside inner disk
    inner_r = int(p.inner_ratio_for_bias * r)
    inner_mask = _disk_mask(mask.shape, cx, cy, inner_r)
    inner_area = int(np.sum(cv2.bitwise_and(mask, inner_mask) > 0))
    center_bias = (inner_area / max(1, contam_area)) if contam_area > 0 else 0.0

    # contrast statistics
    z_vals = z[mask > 0]
    z95 = float(np.percentile(z_vals, 95)) if z_vals.size else 0.0
    z_mean = float(np.mean(z_vals)) if z_vals.size else 0.0

    return dict(
        wafer_area_px=float(wafer_area),
        eval_area_px=float(eval_area),
        contam_area_px=float(contam_area),
        area_pct=float(area_pct),
        blob_count=blob_count,
        max_blob_pct=float(max_blob_pct),
        center_bias=float(center_bias),
        z95=z95,
        z_mean=z_mean,
        rim_only=float(1.0 if seg["flags"].get("rim_only", False) else 0.0),
    )


def score_features(f: Dict[str, float], p: ContamParams) -> Dict[str, Any]:
    """Aggregate feature measurements into a contamination score and grade."""
    # A-guard: force grade A if extremely low contamination or rim-only
    rim_only = bool(f.get("rim_only", 0.0) >= 0.5)
    if f["area_pct"] <= p.force_A_area_pct or rim_only:
        return dict(
            score=0.0,
            grade="A",
            components=dict(area=0.0, center=0.0, max_blob=0.0, contrast=0.0),
            guard=dict(force_A=True, reason=("rim_only" if rim_only else "low_area")),
        )

    # normalize each metric to 0..100 using caps
    s_area = min(100.0, 100.0 * (f["area_pct"] / p.cap_area_pct))
    s_max_blob = min(100.0, 100.0 * (f["max_blob_pct"] / p.cap_max_blob_pct))
    s_contrast = min(100.0, 100.0 * (f["z95"] / p.cap_z95))
    s_center = 100.0 * float(f["center_bias"])  # already between 0 and 1

    total = (
        p.w_area * s_area
        + p.w_center_bias * s_center
        + p.w_max_blob * s_max_blob
        + p.w_contrast * s_contrast
    )
    total = float(round(total, 1))

    # grade boundaries
    if total < 10:
        grade = "A"
    elif total < 30:
        grade = "B"
    elif total < 60:
        grade = "C"
    else:
        grade = "D"

    return dict(
        score=total,
        grade=grade,
        components=dict(area=s_area, center=s_center, max_blob=s_max_blob, contrast=s_contrast),
        guard=dict(force_A=False),
    )


def _compose_heatmap(strength_u8: np.ndarray,
                     base_bgr: np.ndarray,
                     eval_mask: np.ndarray,
                     p: ContamParams) -> Tuple[np.ndarray, np.ndarray]:
    """Generate heatmap images: heatmap alone and overlay on original image."""
    cmap_code = _select_colormap_code(p.heat_colormap)
    heat_color = cv2.applyColorMap(strength_u8, cmap_code)

    # heatmap alone: black background outside evaluation region
    heatmap_bgr = cv2.bitwise_and(heat_color, heat_color, mask=eval_mask)

    # overlay: blend heatmap with original
    alpha = float(np.clip(p.heat_alpha, 0.0, 1.0))
    overlay = base_bgr.copy()
    mask_bool = eval_mask > 0
    if np.any(mask_bool):
        roi_src = overlay[mask_bool]
        roi_heat = heat_color[mask_bool]
        blended = (roi_src.astype(np.float32) * (1 - alpha) + roi_heat.astype(np.float32) * alpha).astype(np.uint8)
        overlay[mask_bool] = blended
    return heatmap_bgr, overlay
def _render_colorbar(height: int, cmap_code: int, label: str, bg: Tuple[int,int,int]) -> np.ndarray:
    h = int(max(80, height)); w = 46
    grad = np.linspace(255, 0, h, dtype=np.uint8).reshape(h,1)
    bar  = cv2.applyColorMap(grad, cmap_code)
    canvas = np.full((h, w+72, 3), bg, dtype=np.uint8)
    canvas[:, 16:16+bar.shape[1]] = bar
    # ticks (0,25,50,75,100)
    for t,txt in zip([0, .25, .5, .75, 1.0], ['100','75','50','25','0']):
        y = int(t*(h-1))
        cv2.line(canvas, (12, y), (16, y), (200,200,200), 1, cv2.LINE_AA)
        cv2.putText(canvas, txt, (26+bar.shape[1], y+4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (210,210,210), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (16,0), (16+bar.shape[1]-1, h-1), (230,230,230), 1)
    cv2.putText(canvas, label, (8, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220,220,220), 1, cv2.LINE_AA)
    return canvas

def _compose_heatmap_earth(strength_u8: np.ndarray,
                           wafer_circle: Tuple[int,int,int],
                           paint_mask: np.ndarray,
                           p) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (heatmap_bgr, overlay_bgr, colorbar_bgr) in earth-style.
    - heatmap_bgr: masked heatmap on dark bg
    - overlay_bgr: same but with rim and shading ready for blending/QA
    - colorbar_bgr: vertical legend; can be None if show_colorbar=False
    """
    H, W = strength_u8.shape
    cx, cy, r = wafer_circle
    cmap_code = _select_colormap_code(p.heat_colormap)

    heat_color = cv2.applyColorMap(strength_u8, cmap_code)

    # dark background
    bg = np.full((H, W, 3), p.earth_bg_bgr, dtype=np.uint8)

    # spherical shading (vignette + lambertian light)
    Y, X = np.ogrid[:H, :W]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2).astype(np.float32)/max(1.0, float(r))
    dist = np.clip(dist, 0.0, 1.0)
    vign = (1.0 - dist)
    vign = np.power(vign, 1.0 + 2.0*float(max(0.0, min(1.0, p.earth_vignette_strength))))  # 0..1

    dx, dy = p.earth_light_dir
    nrm = (dx*dx + dy*dy)**0.5 or 1.0
    dx, dy = dx/nrm, dy/nrm
    lam = ((X - cx)*dx + (Y - cy)*dy)/max(1.0, float(r))
    lam = 0.5 + 0.5*np.clip(lam, -1.0, 1.0)  # 0..1

    shade = np.clip(0.70 + 0.30*lam, 0.55, 1.10) * (0.80 + 0.20*vign)
    shade = shade[..., None].astype(np.float32)

    shaded = np.clip(heat_color.astype(np.float32) * shade, 0, 255).astype(np.uint8)

    # mask & compose
    m = (paint_mask > 0).astype(np.uint8)
    heat_on_bg = bg.copy()
    heat_on_bg[m.astype(bool)] = shaded[m.astype(bool)]

    # thin rim
    rim = np.zeros((H, W), np.uint8)
    cv2.circle(rim, (cx, cy), r, 255, 2)
    rim3 = cv2.cvtColor(rim, cv2.COLOR_GRAY2BGR)
    heat_on_bg = np.where(rim3>0, np.clip(heat_on_bg.astype(np.int16)+28, 0,255).astype(np.uint8), heat_on_bg)

    colorbar = _render_colorbar(p.colorbar_height_px, cmap_code, p.colorbar_label, p.earth_bg_bgr) if getattr(p, 'show_colorbar', True) else None
    return heat_on_bg, heat_on_bg.copy(), colorbar

def draw_overlay(bgr: np.ndarray, seg: Dict[str, Any], p: Optional[ContamParams] = None) -> np.ndarray:
    """Draw detection overlays on top of an image.

    If `p` is provided and heatmap is enabled, the heatmap will be blended
    beneath the contour/wafer outline overlay.
    """
    vis = bgr.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    if p is not None and p.enable_heatmap:
        (_hm, overlay), _ = _compose_heatmap_safe(seg, vis, p)
        vis = overlay

    mask = seg["mask"]
    cx, cy, r = seg["wafer_circle"]
    r_eval = int(seg.get("eval_r", int(0.92 * r)))

    # draw contours
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = found[0] if len(found) == 2 else found[1]
    if len(cnts):
        cv2.drawContours(vis, cnts, -1, (0, 200, 255), 2)  # orange

    # wafer rim (green) and evaluation rim (cyan)
    cv2.circle(vis, (cx, cy), r, (0, 255, 0), 2)
    cv2.circle(vis, (cx, cy), r_eval, (255, 255, 0), 2)

    # inner region (for center bias) – dashed yellow-ish line
    inner_r = int(0.6 * r)
    cv2.circle(vis, (cx, cy), inner_r, (255, 200, 0), 1, lineType=cv2.LINE_AA)
    return vis


def score_contamination(
    bgr: np.ndarray,
    clean_ref_bgr: Optional[np.ndarray] = None,
    wafer_circle: Optional[Tuple[int, int, int]] = None,
    params: Optional[ContamParams] = None,
    want_overlay: bool = False,
) -> Dict[str, Any]:
    """High-level contamination analysis, scoring, and optional visualization.

    Parameters
    ----------
    bgr : np.ndarray
        Input image (BGR or grayscale).
    clean_ref_bgr : Optional[np.ndarray]
        Optional clean reference image of the same size.
    wafer_circle : Optional[Tuple[int,int,int]]
        Manual wafer circle if auto-detection is disabled.
    params : Optional[ContamParams]
        Custom detection parameters; if None, default parameters are used.
    want_overlay : bool
        Whether to include overlay images in the output.

    Returns
    -------
    Dict[str, Any]
        Results containing measured features, score/grade, and optional
        heatmaps/overlays.
    """
    p = params or ContamParams()
    seg = segment_contamination(bgr, clean_ref_bgr, wafer_circle, p)
    feats = measure_features(seg, p)
    scored = score_features(feats, p)

    out: Dict[str, Any] = dict(features=feats, result=scored)

    # generate heatmap outputs
    if p.enable_heatmap:
        # ensure we have a 3-channel BGR image for blending
        if bgr.ndim == 2:
            base = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        elif bgr.ndim == 3 and bgr.shape[2] == 4:
            # convert BGRA to BGR by dropping alpha
            base = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
        else:
            base = bgr.copy()
        (heatmap_bgr, overlay_heat_bgr), colorbar_bgr = _compose_heatmap_safe(seg, base, p)
        out["heatmap_bgr"] = heatmap_bgr
        out["overlay_heat_bgr"] = overlay_heat_bgr
        if colorbar_bgr is not None:
            out["colorbar_bgr"] = colorbar_bgr

    # optional overlay including contours and circles
    if want_overlay:
        # use a safe 3-channel base for overlay drawing
        if bgr.ndim == 2:
            base_overlay = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        elif bgr.ndim == 3 and bgr.shape[2] == 4:
            base_overlay = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
        else:
            base_overlay = bgr.copy()
        out["overlay_bgr"] = draw_overlay(base_overlay, seg, p if p.enable_heatmap else None)

    # debug info for diagnostics
    out["debug"] = dict(
        wafer_circle=seg["wafer_circle"],
        eval_r=int(seg.get("eval_r", 0)),
        diff_mode=seg["flags"].get("diff_mode", "dark"),
        params=p.__dict__.copy(),
    )
    return out
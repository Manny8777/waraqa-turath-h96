#!/usr/bin/env python3
"""
scripts/turath_page_clean.py — Grayscale Classical Arabic Book-Scan Geometry & Illumination Cleaner.

Implements zero-binarization (8-bit grayscale preserving) pre-OCR cleanup tailored for
neural CTC readers (`v3-turath-h96`, H=96) and PP-OCRv5 DBNet line detection on vintage
Arabic prints (1893 Bulaq, 1911 Ottoman, 1930 Misriyya, 1937 Shakir, 1952-1955 Halabi):

  1. Dark Scan-Border & Spine-Gutter Masking (`clean_scan_borders`):
     Replaces black scanner edges / dark binding gutter bars at page borders with clean paper tone
     so layout & frame detectors never confuse dark borders with text or rules.
  2. Cubic Spine-Curvature Dewarping (`dewarp_curved_baselines`):
     Estimates horizontal baseline curvature dy(x) across vertical strips (bowed lines near thick
     book bindings) and flattens curved lines via `cv2.remap` (`INTER_CUBIC`) whenever bow >= 3.0 px,
     preventing rectangular line boxes from clipping adjacent lines.
  3. Smooth Background Illumination Normalization (`normalize_illumination_gray`):
     Morphological ink-closing + large-sigma Gaussian background division removes yellowed paper,
     uneven lighting, and spine shadows while keeping soft 8-bit grayscale anti-aliasing intact
     (NEVER applies Otsu/Sauvola hard 1-bit thresholding that destroys faint hamzas & nuqat).
  4. Micro-Dust Despeckle (`despeckle_preserve_nuqat`):
     Connected-component filter that erases only isolated 1-2 px scanner dust specks while strictly
     preserving >= 3 px Arabic dots (nuqat), sukun, and faint letterpress marks.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np


def clean_scan_borders(gray: np.ndarray, max_border_frac: float = 0.06) -> tuple[np.ndarray, bool]:
    """Mask solid dark scanner borders or dark gutter strips touching the 4 outer edges of a page."""
    h, w = gray.shape
    if min(h, w) < 128:
        return gray, False
    interior = gray[int(h * 0.12) : int(h * 0.88), int(w * 0.12) : int(w * 0.88)]
    paper = int(np.percentile(interior, 92))
    dark_thr = max(60, int(paper * 0.58))

    out = gray.copy()
    changed = False

    max_top = int(h * max_border_frac)
    top_cut = 0
    for y in range(max_top):
        if float((gray[y, :] < dark_thr).mean()) >= 0.45:
            top_cut = y + 1
        elif y > top_cut + 2:
            break
    if top_cut > 0:
        out[:top_cut, :] = paper
        changed = True

    bot_cut = 0
    for dy in range(max_top):
        y = h - 1 - dy
        if float((gray[y, :] < dark_thr).mean()) >= 0.45:
            bot_cut = dy + 1
        elif dy > bot_cut + 2:
            break
    if bot_cut > 0:
        out[h - bot_cut :, :] = paper
        changed = True

    max_side = int(w * max_border_frac)
    left_cut = 0
    for x in range(max_side):
        if float((gray[:, x] < dark_thr).mean()) >= 0.40:
            left_cut = x + 1
        elif x > left_cut + 2:
            break
    if left_cut > 0:
        out[:, :left_cut] = paper
        changed = True

    right_cut = 0
    for dx in range(max_side):
        x = w - 1 - dx
        if float((gray[:, x] < dark_thr).mean()) >= 0.40:
            right_cut = dx + 1
        elif dx > right_cut + 2:
            break
    if right_cut > 0:
        out[:, w - right_cut :] = paper
        changed = True

    return out, changed


def dewarp_curved_baselines(
    gray: np.ndarray,
    n_slices: int = 13,
    min_bow_px: float = 3.0,
    max_bow_px: float = 42.0,
    *,
    column_offsets: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Detect and flatten horizontal baseline curvature (spine bow) across the page width.
    Uses 1D vertical projection phase correlation across vertical strips in the central text block,
    fits a smooth cubic curve dy(x), and flattens via `cv2.remap` if `min_bow_px <= bow <= max_bow_px`.
    """
    h, w = gray.shape
    if column_offsets is not None:
        if column_offsets.shape != (w,) or not np.issubdtype(column_offsets.dtype, np.floating):
            raise ValueError("column_offsets must be a floating array of page width")
        column_offsets.fill(0)
    if min(h, w) < 300:
        return gray, 0.0

    y0, y1 = int(h * 0.14), int(h * 0.86)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    roi = gray[y0:y1, x0:x1]
    rh, rw = roi.shape
    if rh < 160 or rw < 200:
        return gray, 0.0

    otsu, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = (roi < min(200, max(75, int(otsu)))).astype(np.float32)
    if float(ink.sum()) < 800.0:
        return gray, 0.0

    strip_w = rw // n_slices
    if strip_w < 16:
        return gray, 0.0

    profiles: list[np.ndarray] = []
    xs: list[float] = []
    valid_mask: list[bool] = []
    for s in range(n_slices):
        sx0 = s * strip_w
        sx1 = rw if s == n_slices - 1 else (s + 1) * strip_w
        prof = ink[:, sx0:sx1].sum(axis=1)
        prof_smooth = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 9), 2.0).ravel()
        xs.append(x0 + 0.5 * (sx0 + sx1))
        profiles.append(prof_smooth)
        valid_mask.append(float(prof.sum()) >= 40.0 and float(np.std(prof_smooth)) >= 1.2)

    if sum(valid_mask) < 6:
        return gray, 0.0

    # Accumulate relative vertical shifts between adjacent active strips via bounded cross-correlation
    max_lag = min(18, rh // 14)
    dys = np.zeros(n_slices, dtype=np.float64)
    active_idxs = [i for i, ok in enumerate(valid_mask) if ok]
    mid_pos = len(active_idxs) // 2

    def _rel_shift(p_ref: np.ndarray, p_cur: np.ndarray) -> float:
        a = p_ref - float(np.mean(p_ref))
        b = p_cur - float(np.mean(p_cur))
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-6:
            return 0.0
        best_lag = 0
        best_c = -1.0
        for lag in range(-max_lag, max_lag + 1):
            if lag < 0:
                c = float(np.dot(a[-lag:], b[: rh + lag])) / denom
            elif lag > 0:
                c = float(np.dot(a[: rh - lag], b[lag:])) / denom
            else:
                c = float(np.dot(a, b)) / denom
            if c > best_c:
                best_c = c
                best_lag = lag
        if best_c < 0.32:
            return 0.0
        return float(best_lag)

    for k in range(mid_pos + 1, len(active_idxs)):
        i_prev, i_cur = active_idxs[k - 1], active_idxs[k]
        if i_cur - i_prev <= 2:
            dys[i_cur] = dys[i_prev] + _rel_shift(profiles[i_prev], profiles[i_cur])
    for k in range(mid_pos - 1, -1, -1):
        i_next, i_cur = active_idxs[k + 1], active_idxs[k]
        if i_next - i_cur <= 2:
            dys[i_cur] = dys[i_next] + _rel_shift(profiles[i_next], profiles[i_cur])

    fit_x = np.array([xs[i] / float(w) for i in active_idxs], dtype=np.float64)
    fit_y = np.array([dys[i] for i in active_idxs], dtype=np.float64)

    # Remove pure linear tilt component first so we measure true non-linear bow/curvature
    lin_coef = np.polyfit(fit_x, fit_y, 1)
    lin_y = np.polyval(lin_coef, fit_x)
    resid_bow = float(np.max(fit_y - lin_y) - np.min(fit_y - lin_y))
    total_span = float(np.max(fit_y) - np.min(fit_y))
    if resid_bow < min_bow_px or total_span > max_bow_px:
        return gray, 0.0

    poly = np.polyfit(fit_x, fit_y, 3)
    full_x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)
    col_dy = np.polyval(poly, full_x_norm).astype(np.float32)
    col_dy -= float(np.median(col_dy))

    bow_px = float(np.max(col_dy) - np.min(col_dy))
    if bow_px < min_bow_px or bow_px > max_bow_px:
        return gray, 0.0

    paper = int(np.percentile(roi, 94))
    grid_x = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
    grid_y = np.arange(h, dtype=np.float32)[:, None] + col_dy[None, :]
    dewarped = cv2.remap(
        gray,
        grid_x,
        grid_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=paper,
    )
    if column_offsets is not None:
        column_offsets[:] = col_dy
    return dewarped, round(bow_px, 2)


def normalize_illumination_gray(gray: np.ndarray, target_paper: float = 248.0) -> tuple[np.ndarray, bool]:
    """
    Divide grayscale image by smooth background paper illumination field (morphological close + large Gaussian)
    ONLY when illumination unevenness / yellowed background warrants it. Never hard-binarizes.
    """
    h, w = gray.shape
    if min(h, w) < 96:
        return gray, False

    interior = gray[int(h * 0.08) : int(h * 0.92), int(w * 0.08) : int(w * 0.92)]
    p95 = float(np.percentile(interior, 95))
    p50 = float(np.percentile(interior, 50))
    # Skip clean digital-born white-background pages that already have uniform >=248 paper
    bg_small = cv2.GaussianBlur(cv2.resize(interior, (120, 160), interpolation=cv2.INTER_AREA), (21, 21), 7.0)
    bg_spread = float(np.percentile(bg_small, 95) - np.percentile(bg_small, 10))
    if p95 >= 246.0 and p50 >= 235.0 and bg_spread < 12.0:
        return gray, False

    # Estimate ink-free background paper field at 1/4 resolution for speed (~3ms/page)
    sh, sw = max(32, h // 4), max(32, w // 4)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k_close)
    bg_low = cv2.GaussianBlur(closed, (0, 0), sigmaX=max(8.0, min(sh, sw) * 0.06))
    bg = cv2.resize(bg_low, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    norm = (gray.astype(np.float32) / np.maximum(bg, 45.0)) * target_paper
    out = np.clip(np.rint(norm), 0, 255).astype(np.uint8)
    return out, True


def despeckle_preserve_nuqat(gray: np.ndarray, max_speck_area: int = 2) -> tuple[np.ndarray, int]:
    """
    Remove isolated 1-2 px dark dust/salt-and-pepper specks while strictly preserving >= 3 px Arabic nuqat,
    hamzas, and faint harakat. Operates softly by blending removed specks back to local paper brightness.
    """
    h, w = gray.shape
    if min(h, w) < 96:
        return gray, 0
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    dark = (gray < min(205, max(80, int(otsu)))).astype(np.uint8)
    # Dilate main ink slightly first? No: 8-connected components ensures a 1-2px speck touching a letter is kept,
    # and only truly isolated specks surrounded on all 8 neighbors by paper are removed!
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n_labels <= 1:
        return gray, 0
    areas = stats[:, cv2.CC_STAT_AREA]
    # Keep background (label 0) false; mark isolated 1..max_speck_area components
    tiny_ids = np.where((np.arange(n_labels) > 0) & (areas <= max_speck_area))[0]
    if len(tiny_ids) == 0:
        return gray, 0
    # Safety cap: if > 15,000 tiny specks exist (e.g. halftone dithering pattern), skip so dithered strokes aren't erased
    if len(tiny_ids) > 15000:
        return gray, 0
    lut = np.zeros(n_labels, dtype=np.uint8)
    lut[tiny_ids] = 1
    speck_mask = lut[labels] > 0
    paper_local = cv2.medianBlur(gray, 5)
    out = gray.copy()
    out[speck_mask] = paper_local[speck_mask]
    return out, int(len(tiny_ids))


def clean_turath_page_gray(
    gray: np.ndarray,
    *,
    enable_borders: bool = True,
    enable_dewarp: bool = True,
    enable_illum: bool = True,
    enable_despeckle: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the full zero-binarization classical Arabic scan cleanup pipeline on an 8-bit grayscale page."""
    out = gray
    meta: dict[str, Any] = {
        "borders_cleaned": False,
        "dewarp_bow_px": 0.0,
        "illum_normalized": False,
        "specks_removed": 0,
    }
    if enable_borders:
        out, b_chg = clean_scan_borders(out)
        meta["borders_cleaned"] = b_chg
    if enable_illum:
        out, i_chg = normalize_illumination_gray(out)
        meta["illum_normalized"] = i_chg
    if enable_despeckle:
        out, n_sp = despeckle_preserve_nuqat(out, max_speck_area=2)
        meta["specks_removed"] = n_sp
    if enable_dewarp:
        out, bow = dewarp_curved_baselines(out)
        meta["dewarp_bow_px"] = bow
    return out, meta

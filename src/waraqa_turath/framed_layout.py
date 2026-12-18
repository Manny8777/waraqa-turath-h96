#!/usr/bin/env python3
"""
scripts/framed_layout.py — Framed-Margin-Aware & Scale-Aware Arabic Layout Post-Processor.

Solves two layout bottlenecks between DBNet/Heron and `v3-turath-h96` on classical Arabic prints:
  1. Framed Historical Prints (e.g. 1893 Bulaq Sultaniyya, 1911 Ottoman Turkish):
     - Detects genuine vertical/horizontal double-border page frames via tall morphological
       stroke filtering (~2-3ms/page, zero false triggers on modern unframed books).
     - Splits any DBNet line box that crosses a vertical frame wall BEFORE line cropping so
       side-margin hawashi never fuse with body lines across `||` borders.
     - Reorders Heron/Waraqa output deterministically:
       `top_header/pagenum -> inner_matn (strictly top-to-bottom RTL) -> right_margin -> left_margin -> footer/footnote`,
       relabeling outer side-margin boxes cleanly as `marginalia` so hawashi never interleave into matn.
  2. Multi-Font Matn + Sharh Prints (e.g. 1930 Dar al-Kutub Misriyya):
     - Scale-aware collinear merging using local pair line height (`min(ah, bh)`) with a
       height-ratio guard (`>= 0.55`) instead of global `median(h)`, so large-font Matn lines
       above small-font Sharh lines merge cleanly instead of splitting into false poetry couplets.
     - Suppresses tiny floating-harakat sub-boxes trapped inside/hugging a tall parent line box.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class PageFrame:
    """Detected inner matn frame coordinates on a deskewed page image."""
    x_left_outer: int    # left edge of left vertical border (margin stays strictly < this)
    x_left_inner: int    # right edge of left vertical border (matn stays strictly >= this)
    x_right_inner: int   # left edge of right vertical border (matn stays strictly <= this)
    x_right_outer: int   # right edge of right vertical border (margin stays strictly > this)
    y_top_outer: int     # top edge of top frame border (header stays strictly < this)
    y_top_inner: int     # bottom edge of top frame border
    y_bot_inner: int     # top edge of bottom frame border
    y_bot_outer: int     # bottom edge of bottom frame border (footer stays strictly > this)
    page_w: int
    page_h: int


def _cluster_runs(indices: np.ndarray, max_gap: int = 24) -> list[tuple[int, int]]:
    if indices.size == 0:
        return []
    clusters: list[tuple[int, int]] = []
    start = int(indices[0])
    prev = start
    for x in indices[1:]:
        xi = int(x)
        if xi - prev > max_gap:
            clusters.append((start, prev))
            start = xi
        prev = xi
    clusters.append((start, prev))
    return clusters


def detect_page_frame(gray: np.ndarray) -> Optional[PageFrame]:
    """
    Detect a genuine printed vertical page frame (single or double border `||`) on a grayscale page.
    Returns `PageFrame` ONLY when clear left & right vertical borders span >= 45% of page height
    in parallel and enclose >= 35% of page width; returns `None` on unframed modern pages.
    """
    if gray is None or gray.ndim != 2:
        return None
    H, W = gray.shape
    if H < 300 or W < 200:
        return None

    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    thr = min(200, max(90, int(otsu)))
    ink = (gray < thr).astype(np.uint8)

    # Bridge tiny scan gaps/wobble vertically, then keep ONLY tall vertical lines (>= 8.5% H).
    # Normal Arabic ascenders are <= 2.5% H, so all body text disappears completely.
    v_close = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((19, 5), np.uint8))
    min_stroke_h = max(65, int(round(H * 0.085)))
    v_lines = cv2.morphologyEx(v_close, cv2.MORPH_OPEN, np.ones((min_stroke_h, 1), np.uint8))

    # Slight horizontal dilation (7px) before column coverage bridges 3-5px page curvature/bow
    # on aged scans (e.g. 1893 Sultaniyya) without affecting unframed pages.
    v_bow = cv2.dilate(v_lines, np.ones((1, 7), np.uint8))
    col_cov = v_bow.mean(axis=0)
    strong_cols = np.where(col_cov >= 0.28)[0]
    if strong_cols.size == 0:
        return None

    # Group double borders `||` (typically 8-22px apart) into single border clusters
    raw_clusters = _cluster_runs(strong_cols, max_gap=max(20, int(round(W * 0.022))))

    # Measure vertical span [y_min, y_max] for each candidate border cluster
    borders: list[tuple[int, int, int, int, float]] = []  # (x_min, x_max, y_min, y_max, span_frac)
    for x0, x1 in raw_clusters:
        # Exclude extreme scan-edge black shadows (outer 1.2% of image)
        if x1 < int(W * 0.012) or x0 > int(W * 0.988):
            continue
        # Reject huge solid black scan bars (> 5.5% of page width)
        if (x1 - x0) > max(44, int(W * 0.055)):
            continue
        band = v_lines[:, x0 : x1 + 1].max(axis=1)
        ys = np.where(band > 0)[0]
        if ys.size == 0:
            continue
        y_min, y_max = int(ys[0]), int(ys[-1])
        span_frac = float(y_max - y_min) / float(H)
        fill_frac = float(band[y_min : y_max + 1].mean())
        if span_frac >= 0.45 and fill_frac >= 0.55:
            # Tighten x bounds back to exact un-dilated vertical stroke columns
            raw_x = np.where(v_lines[y_min : y_max + 1, x0 : x1 + 1].any(axis=0))[0]
            if raw_x.size == 0:
                continue
            rx0 = x0 + int(raw_x[0])
            rx1 = x0 + int(raw_x[-1])
            borders.append((rx0, rx1, y_min, y_max, span_frac))

    if len(borders) < 2:
        return None

    # Pick the best parallel (left, right) vertical border pair enclosing the main matn body.
    # On 2-border books (1893 Sultaniyya, 1911 Turkish) there is 1 pair; on 3-border matn+hawashi
    # books, pick the widest interior pair with maximum parallel vertical overlap and central ink mass.
    best_pair: Optional[tuple[tuple[int, int, int, int, float], tuple[int, int, int, int, float]]] = None
    best_score = -1.0
    for i in range(len(borders)):
        L = borders[i]
        for j in range(i + 1, len(borders)):
            R = borders[j]
            inner_w = R[0] - L[1]
            if inner_w < int(W * 0.35):
                continue
            ov_top = max(L[2], R[2])
            ov_bot = min(L[3], R[3])
            ov_h = ov_bot - ov_top
            if ov_h < int(H * 0.45):
                continue
            # Prefer a genuine inner frame (no third tall border splitting the interior into two halves)
            has_split_inside = any(
                k != i and k != j and (L[1] + int(W * 0.12) < borders[k][0] < R[0] - int(W * 0.12))
                for k in range(len(borders))
            )
            if has_split_inside:
                continue
            interior_ink = float(ink[ov_top:ov_bot, L[1] + 4 : R[0] - 4].mean()) if R[0] - L[1] > 10 else 0.0
            score = (ov_h / float(H)) * (inner_w / float(W)) * (0.5 + interior_ink * 4.0)
            if score > best_score:
                best_score = score
                best_pair = (L, R)

    if best_pair is None:
        return None

    L, R = best_pair
    x_l_out, x_l_in = max(0, L[0] - 2), min(W - 1, L[1] + 2)
    x_r_in, x_r_out = max(0, R[0] - 2), min(W - 1, R[1] + 2)
    y_top_est = min(L[2], R[2])
    y_bot_est = max(L[3], R[3])

    # Refine top & bottom horizontal frame borders strictly inside [x_l_out .. x_r_out]
    h_close = cv2.morphologyEx(ink[:, x_l_out : x_r_out + 1], cv2.MORPH_CLOSE, np.ones((3, 15), np.uint8))
    min_h_len = max(80, int(round((x_r_out - x_l_out) * 0.45)))
    h_lines = cv2.morphologyEx(h_close, cv2.MORPH_OPEN, np.ones((1, min_h_len), np.uint8))
    row_cov = h_lines.mean(axis=1)

    top_band = np.where(row_cov[max(0, y_top_est - 45) : min(H, y_top_est + 55)] >= 0.45)[0]
    if top_band.size > 0:
        off_t = max(0, y_top_est - 45)
        y_t_out = max(0, off_t + int(top_band[0]) - 2)
        y_t_in = min(H - 1, off_t + int(top_band[-1]) + 2)
    else:
        y_t_out = max(0, y_top_est - 2)
        y_t_in = min(H - 1, y_top_est + 4)

    bot_band = np.where(row_cov[max(0, y_bot_est - 55) : min(H, y_bot_est + 45)] >= 0.45)[0]
    if bot_band.size > 0:
        off_b = max(0, y_bot_est - 55)
        y_b_in = max(0, off_b + int(bot_band[0]) - 2)
        y_b_out = min(H - 1, off_b + int(bot_band[-1]) + 2)
    else:
        y_b_in = max(0, y_bot_est - 4)
        y_b_out = min(H - 1, y_bot_est + 2)

    return PageFrame(
        x_left_outer=x_l_out,
        x_left_inner=x_l_in,
        x_right_inner=x_r_in,
        x_right_outer=x_r_out,
        y_top_outer=y_t_out,
        y_top_inner=y_t_in,
        y_bot_inner=y_b_in,
        y_bot_outer=y_b_out,
        page_w=W,
        page_h=H,
    )


def split_boxes_at_frame(
    boxes: list[tuple[int, int, int, int]],
    frame: Optional[PageFrame],
    min_piece_w: int = 18,
) -> list[tuple[int, int, int, int]]:
    """
    Split any DBNet line box that crosses a detected vertical frame border (`||`) BEFORE line cropping,
    so body lines stay 100% border-free and never swallow side-margin hawashi text.
    """
    if not frame or not boxes:
        return list(boxes)

    out: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in boxes:
        cy = 0.5 * (y0 + y1)
        # Only split boxes vertically aligned with the framed body region
        if cy < frame.y_top_outer - 8 or cy > frame.y_bot_outer + 8:
            out.append((x0, y0, x1, y1))
            continue

        pieces: list[tuple[int, int]] = [(x0, x1)]
        # Split / trim across left frame wall
        next_pieces: list[tuple[int, int]] = []
        for px0, px1 in pieces:
            if px0 < frame.x_left_inner and px1 > frame.x_left_outer:
                left_w = frame.x_left_outer - px0
                right_w = px1 - frame.x_left_inner
                if left_w >= min_piece_w:
                    next_pieces.append((px0, frame.x_left_outer))
                if right_w >= min_piece_w:
                    next_pieces.append((frame.x_left_inner, px1))
                elif left_w < min_piece_w:
                    # Tiny fragment sitting purely on the frame border — drop
                    pass
            else:
                next_pieces.append((px0, px1))
        pieces = next_pieces

        # Split / trim across right frame wall
        final_pieces: list[tuple[int, int]] = []
        for px0, px1 in pieces:
            if px0 < frame.x_right_outer and px1 > frame.x_right_inner:
                left_w = frame.x_right_inner - px0
                right_w = px1 - frame.x_right_outer
                if left_w >= min_piece_w:
                    final_pieces.append((px0, frame.x_right_inner))
                if right_w >= min_piece_w:
                    final_pieces.append((frame.x_right_outer, px1))
            else:
                final_pieces.append((px0, px1))

        for px0, px1 in final_pieces:
            if px1 - px0 >= 12:
                out.append((int(px0), int(y0), int(px1), int(y1)))
    return out


def merge_collinear_boxes_smart(
    boxes: list[tuple[int, int, int, int]],
    page_w: int,
    frame: Optional[PageFrame] = None,
    max_gap_frac: float = 0.055,
) -> list[tuple[int, int, int, int]]:
    """
    Scale-aware non-chaining collinear line merger:
      - Uses LOCAL pair height `pair_h = min(ah, bh)` with a size-ratio guard (`>= 0.55`)
        instead of global `median(h)`, so large-font Matn lines above small-font Sharh
        (e.g. 1930 Misriyya) reunite cleanly without breaking small lines.
      - Never merges across a detected vertical frame wall or outer margin boundary.
      - Suppresses tiny floating-harakat sub-boxes trapped inside/hugging a taller parent line.
    """
    if len(boxes) <= 1:
        return list(boxes)

    def _x_zone(b: tuple[int, int, int, int]) -> int:
        cx = 0.5 * (b[0] + b[2])
        if frame is not None:
            cy = 0.5 * (b[1] + b[3])
            if frame.y_top_outer - 8 <= cy <= frame.y_bot_outer + 8:
                if cx < frame.x_left_outer:
                    return -1
                if cx > frame.x_right_outer:
                    return 1
                return 0
            return 2  # header/footer outside vertical frame
        frac = cx / max(1, page_w)
        if frac < 0.14:
            return -1
        if frac > 0.86:
            return 1
        return 0

    hs = [b[3] - b[1] for b in boxes if (b[3] - b[1]) >= 8]
    med_h = float(np.median(hs)) if hs else 32.0
    ordered = sorted(boxes, key=lambda b: (round((b[1] + b[3]) * 0.5 / max(1.0, med_h * 0.45)), b[0]))
    merged: list[tuple[int, int, int, int]] = []

    for b in ordered:
        bx0, by0, bx1, by1 = b
        bh = by1 - by0
        bz = _x_zone(b)
        did_merge = False
        if bh >= max(10.0, 0.38 * med_h):
            bcy = 0.5 * (by0 + by1)
            for i in range(len(merged) - 1, -1, -1):
                ax0, ay0, ax1, ay1 = merged[i]
                ah = ay1 - ay0
                if ah < max(10.0, 0.38 * med_h):
                    continue
                if _x_zone(merged[i]) != bz:
                    continue
                # Height ratio guard: never merge a tall body line with a tiny diacritic/gloss fragment
                pair_min_h = float(min(ah, bh))
                pair_max_h = float(max(ah, bh))
                if pair_min_h / max(1.0, pair_max_h) < 0.55:
                    continue
                acy = 0.5 * (ay0 + ay1)
                if abs(acy - bcy) > 0.35 * pair_max_h:
                    continue
                v_ov = min(ay1, by1) - max(ay0, by0)
                if v_ov < 0.52 * pair_min_h:
                    continue
                if (max(ay1, by1) - min(ay0, by0)) > 1.45 * pair_max_h:
                    continue
                h_gap = max(bx0 - ax1, ax0 - bx1)
                max_gap = min(page_w * max_gap_frac, 1.35 * pair_max_h)
                if -0.25 * pair_max_h <= h_gap <= max_gap:
                    merged[i] = (min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1))
                    did_merge = True
                    break
        if not did_merge:
            merged.append(b)

    # Suppress tiny floating-harakat sub-boxes trapped inside/hugging a much taller parent line
    # (e.g., 1930 Misriyya large Matn shaddas/fathas detected as separate micro-boxes above letters)
    cleaned: list[tuple[int, int, int, int]] = []
    drop_idx: set[int] = set()
    for i, (ax0, ay0, ax1, ay1) in enumerate(merged):
        ah = ay1 - ay0
        aw = ax1 - ax0
        if aw <= 0 or ah <= 0:
            drop_idx.add(i)
            continue
        for j, (bx0, by0, bx1, by1) in enumerate(merged):
            if i == j or j in drop_idx:
                continue
            bh = by1 - by0
            bw = bx1 - bx0
            if bh < ah * 1.85 or bw < aw * 1.8:
                continue
            h_ov = min(ax1, bx1) - max(ax0, bx0)
            if h_ov < 0.65 * aw:
                continue
            v_ov = min(ay1, by1) - max(ay0, by0)
            # Either enclosed inside parent or hugging its top/bottom harakat halo
            if v_ov >= 0.30 * ah or (0 <= by0 - ay1 <= 0.12 * bh and aw < 0.28 * bw):
                drop_idx.add(i)
                break
    for i, b in enumerate(merged):
        if i not in drop_idx:
            cleaned.append(b)
    return cleaned


def _order_zone_rtl(indices: list[int], lines: list[Any]) -> list[int]:
    """Order line indices within a single zone strictly top-to-bottom, right-to-left on the same row."""
    if len(indices) <= 1:
        return list(indices)
    items = sorted(indices, key=lambda i: (lines[i].box[1], -lines[i].box[2]))
    rows: list[list[int]] = []
    row_spans: list[tuple[int, int]] = []
    for idx in items:
        _, y0, _, y1 = lines[idx].box
        h = max(4, y1 - y0)
        placed = False
        for r_i, (ry0, ry1) in enumerate(row_spans):
            rh = max(4, ry1 - ry0)
            v_ov = min(y1, ry1) - max(y0, ry0)
            if v_ov >= 0.45 * min(h, rh):
                rows[r_i].append(idx)
                row_spans[r_i] = (min(ry0, y0), max(ry1, y1))
                placed = True
                break
        if not placed:
            rows.append([idx])
            row_spans.append((y0, y1))
    ordered: list[int] = []
    for row in rows:
        # Arabic RTL: rightmost fragment (largest x1 / center-x) comes FIRST on the same line
        row.sort(key=lambda i: -(lines[i].box[0] + lines[i].box[2]))
        ordered.extend(row)
    return ordered


def reorder_framed_page(page: Any, frame: Optional[PageFrame]) -> dict[str, list[int]]:
    """
    Framed-margin-aware post-processor applied right after Heron/Waraqa `build_page`:
      - Separates lines deterministically by detected page frame geometry:
        `top_header -> inner_matn -> right_margin -> left_margin -> bottom_footer`.
      - Relabels outer side-margin boxes cleanly to `Role.MARGINALIA` and bottom outside-frame
        boxes to `Role.FOOTNOTE` (preserving `pagenum`/`header` above the frame).
      - Forces inner-frame lines mistakenly tagged as `marginalia`/`caption`/`footnote` back to `Role.BODY`.
      - Updates `page.order` in-place so `body_text` is 100% unpolluted framed matn and
        `all_text` reads matn completely before side-margin hawashi and footnotes.
    """
    lines = getattr(page, "lines", None) or []
    if not frame or not lines:
        return {}

    # Import Waraqa Role enum cleanly (works even in unit tests with mock string roles)
    role_cls = None
    try:
        from waraqa.book.page import Role as _Role
        role_cls = _Role
    except Exception:
        role_cls = None

    def _set_role(ln: Any, name: str) -> None:
        if role_cls is not None:
            ln.role = getattr(role_cls, name.upper())
        else:
            ln.role = name.lower()

    def _role_str(ln: Any) -> str:
        r = getattr(ln, "role", "body")
        return str(getattr(r, "value", r)).lower()

    z_top: list[int] = []
    z_matn: list[int] = []
    z_right: list[int] = []
    z_left: list[int] = []
    z_bottom: list[int] = []

    for i, ln in enumerate(lines):
        x0, y0, x1, y1 = ln.box
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        rstr = _role_str(ln)

        if cy < frame.y_top_outer - 2:
            z_top.append(i)
            if rstr not in ("pagenum", "header"):
                _set_role(ln, "header")
        elif cy > frame.y_bot_outer + 2:
            z_bottom.append(i)
            if rstr not in ("pagenum", "footnote"):
                _set_role(ln, "footnote")
        elif cx > frame.x_right_outer:
            z_right.append(i)
            _set_role(ln, "marginalia")
        elif cx < frame.x_left_outer:
            z_left.append(i)
            _set_role(ln, "marginalia")
        else:
            z_matn.append(i)
            if rstr in ("marginalia", "caption", "footnote", "other", "figure_text"):
                _set_role(ln, "body")

    o_top = _order_zone_rtl(z_top, lines)
    o_matn = _order_zone_rtl(z_matn, lines)
    o_right = _order_zone_rtl(z_right, lines)
    o_left = _order_zone_rtl(z_left, lines)
    o_bottom = _order_zone_rtl(z_bottom, lines)

    page.order = o_top + o_matn + o_right + o_left + o_bottom
    return {
        "mode": "framed",
        "top": o_top,
        "matn": o_matn,
        "right_margin": o_right,
        "left_margin": o_left,
        "bottom": o_bottom,
    }


def _is_two_column_block(indices: list[int], lines: list[Any], page_w: int) -> bool:
    """Return True if a set of lines genuinely splits into two side-by-side columns."""
    if len(indices) < 4 or page_w <= 0:
        return False
    mid = 0.5 * page_w
    left_ids = [i for i in indices if lines[i].box[2] <= mid + 0.03 * page_w]
    right_ids = [i for i in indices if lines[i].box[0] >= mid - 0.03 * page_w]
    cross_ids = [i for i in indices if lines[i].box[0] < mid - 0.04 * page_w and lines[i].box[2] > mid + 0.04 * page_w]
    if len(left_ids) < 2 or len(right_ids) < 2:
        return False
    if len(cross_ids) > 0.35 * len(indices):
        return False
    # Confirm vertical overlap between left and right columns
    l_y0 = min(lines[i].box[1] for i in left_ids)
    l_y1 = max(lines[i].box[3] for i in left_ids)
    r_y0 = min(lines[i].box[1] for i in right_ids)
    r_y1 = max(lines[i].box[3] for i in right_ids)
    return min(l_y1, r_y1) > max(l_y0, r_y0)


def reorder_unframed_single_column_page(page: Any, page_w: int, page_h: int = 0) -> dict[str, Any]:
    """
    Fix Heron/Waraqa reading-order inversions on unframed single-column Arabic pages:
      1. Prevents `rules._order` from hoisting mid-page `Role.MATN` (and its `pre_matn_headings`)
         above top-of-page `Role.SHARH` / `Role.BODY` (e.g. 1930 Misriyya multi-tier pages).
      2. Prevents Heron partial `footnote`/`body` alternating mislabels from shredding a single
         contiguous footnote block into two out-of-order halves (e.g. Seemorg pages).
      3. Preserves all `ln.role` tags untouched (so downstream footnote stripping for modern
         critical editions is unaffected) and NEVER flattens genuine 2-page spreads, 2-column
         prose/TOC layouts, or 2-column bottom footnote blocks.
    """
    lines = getattr(page, "lines", None) or []
    if len(lines) <= 2 or page_w <= 0:
        return {}
    if getattr(page, "spread", False):
        return {}
    if page_h > 0 and page_w > 1.15 * page_h:
        return {}

    def _role_str(ln: Any) -> str:
        r = getattr(ln, "role", "body")
        return str(getattr(r, "value", r)).lower()

    # Check if the non-header/non-marginalia main body is genuinely single-column
    main_check_ids = [
        i for i, ln in enumerate(lines)
        if _role_str(ln) not in ("header", "pagenum", "marginalia", "other", "figure_text")
    ]
    if len(main_check_ids) < 3:
        return {}
    # If poetry couplets are present, exclude poetry lines from the 2-column prose check
    # (since couplet halves are side-by-side by design, and `_order_zone_rtl` reads them RTL pair-by-pair!)
    prose_check_ids = [i for i in main_check_ids if _role_str(lines[i]) != "poetry"]
    if _is_two_column_block(prose_check_ids, lines, page_w):
        return {}
    # Also guard TOC-style pages where median line width is narrow and very few lines cross center
    mid = 0.5 * page_w
    cross_cnt = sum(1 for i in main_check_ids if lines[i].box[0] < mid < lines[i].box[2])
    med_w_frac = float(np.median([(lines[i].box[2] - lines[i].box[0]) / float(page_w) for i in main_check_ids]))
    if cross_cnt < max(2, int(0.25 * len(main_check_ids))) and med_w_frac < 0.30:
        return {}

    # Preserve genuine 2-column bottom footnotes if present
    fn_ids = [i for i in main_check_ids if _role_str(lines[i]) == "footnote"]
    has_2col_footnotes = _is_two_column_block(fn_ids, lines, page_w)
    fn_2col_set = set(fn_ids) if has_2col_footnotes else set()

    y_all = [lines[i].box[1] for i in main_check_ids]
    y_min_main = min(y_all)
    y_max_main = max(lines[i].box[3] for i in main_check_ids)
    page_span = max(1, y_max_main - y_min_main)

    z_top: list[int] = []
    z_main: list[int] = []
    z_marg: list[int] = []
    z_bot_num: list[int] = []

    for i, ln in enumerate(lines):
        rstr = _role_str(ln)
        if i in fn_2col_set:
            continue
        cy = 0.5 * (ln.box[1] + ln.box[3])
        if rstr == "header" and cy <= y_min_main + 0.08 * page_span:
            z_top.append(i)
        elif rstr == "pagenum":
            if cy <= y_min_main + 0.12 * page_span:
                z_top.append(i)
            else:
                z_bot_num.append(i)
        elif rstr == "marginalia":
            # Only push genuine narrow side-margin notes out of flow
            bw = ln.box[2] - ln.box[0]
            cx = 0.5 * (ln.box[0] + ln.box[2])
            if bw < 0.35 * page_w and (cx < 0.22 * page_w or cx > 0.78 * page_w):
                z_marg.append(i)
            else:
                z_main.append(i)
        elif rstr in ("other", "figure_text"):
            continue
        else:
            z_main.append(i)

    o_top = _order_zone_rtl(z_top, lines)
    o_main = _order_zone_rtl(z_main, lines)
    o_marg = _order_zone_rtl(z_marg, lines)
    o_bot_num = _order_zone_rtl(z_bot_num, lines)

    # Keep original order for 2-column bottom footnotes (if any) and append any dropped out-of-flow lines
    orig_order = list(getattr(page, "order", None) or range(len(lines)))
    o_fn_2col = [i for i in orig_order if i in fn_2col_set]
    placed = set(o_top) | set(o_main) | set(o_marg) | set(o_fn_2col) | set(o_bot_num)
    o_rest = [i for i in orig_order if i not in placed]

    page.order = o_top + o_main + o_marg + o_fn_2col + o_bot_num + o_rest
    return {
        "mode": "unframed_single_column",
        "top": o_top,
        "main": o_main,
        "marginalia": o_marg,
        "footnotes_2col": o_fn_2col,
        "bottom_num": o_bot_num,
    }


def apply_layout_postprocess(
    page: Any,
    page_w: int,
    page_h: int = 0,
    frame: Optional[PageFrame] = None,
) -> dict[str, Any]:
    """Unified post-processor called after Waraqa/Heron `build_page`."""
    if frame is not None:
        return reorder_framed_page(page, frame)
    return reorder_unframed_single_column_page(page, page_w, page_h=page_h)

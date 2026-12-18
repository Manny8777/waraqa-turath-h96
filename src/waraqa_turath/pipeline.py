"""Turath page analysis, integrated with Waraqa 0.1.2's book exporter."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from importlib import import_module
import logging
from threading import RLock

import numpy as np
from PIL import Image

from .framed_layout import (
    apply_layout_postprocess, detect_page_frame, merge_collinear_boxes_smart,
    split_boxes_at_frame,
)
from .page_clean import clean_turath_page_gray, dewarp_curved_baselines

log = logging.getLogger(__name__)
_LOCK = RLock()


@dataclass(frozen=True)
class PageOptions:
    borders: bool = True
    illumination: bool = True
    despeckle: bool = True
    dewarp: bool = True
    framed_layout: bool = True
    merge: bool = True
    reorder: bool = True
    threads: int = 1


def _original_box(box, offsets, height):
    """Enclose the original curved line in source-image coordinates."""
    x0, y0, x1, y1 = box
    shift = offsets[max(0, x0):min(len(offsets), x1)]
    if not shift.size:
        return box
    top = max(0, min(height - 1, int(np.floor(y0 + shift.min()))))
    bottom = max(top + 1, min(height, int(np.ceil(y1 + shift.max()))))
    return (x0, top, x1, bottom)


def analyze_turath_page(models, name, image, source=None, *, options=PageOptions()):
    from waraqa.book import analyze as wa
    from waraqa.book.rules import spread_gutter

    image = wa.flatten_alpha(image)
    gray = wa.to_luma_image(image)
    cleaned, meta = clean_turath_page_gray(
        np.asarray(gray), enable_borders=options.borders,
        enable_illum=options.illumination, enable_despeckle=options.despeckle,
        enable_dewarp=False,
    )
    gray, boxes, angle = wa._auto_orient(models, Image.fromarray(cleaned))
    offsets = np.zeros(gray.width, dtype=np.float32)
    if options.dewarp:
        corrected, bow = dewarp_curved_baselines(np.asarray(gray), column_offsets=offsets)
        if bow:
            gray = Image.fromarray(corrected)
            boxes = models.lines.detect(np.asarray(gray))
        meta["dewarp_bow_px"] = bow

    # Avoid treating a two-page spread as one giant framed page.
    spread = gray.width > 1.15 * gray.height or spread_gutter(boxes, gray.width, gray.height) is not None
    frame = detect_page_frame(np.asarray(gray)) if options.framed_layout and not spread else None
    if frame is not None:
        boxes = split_boxes_at_frame(boxes, frame)
    if options.merge and not spread:
        # Do not merge side-by-side poetry / tables on unframed pages by default.
        if frame is not None:
            boxes = merge_collinear_boxes_smart(boxes, gray.width, frame)

    det = wa.detect(models, gray, boxes=boxes)
    result = wa.build_page(name, gray, det, models.couplets, source, models.tables)
    page = result.page
    page.rotation = angle
    if options.reorder and not spread:
        apply_layout_postprocess(page, gray.width, gray.height, frame)

    # PDF text layer and scan crops must refer to the original (not warped) page.
    oriented = image
    if angle == 90:
        oriented = image.transpose(Image.Transpose.ROTATE_90)
    elif angle == 270:
        oriented = image.transpose(Image.Transpose.ROTATE_270)
    if np.any(offsets):
        for item in [*page.lines, *page.assets]:
            item.box = _original_box(item.box, offsets, gray.height)
    result.crops = {
        asset.file: oriented.crop(wa.asset_crop_box(asset.box, oriented.size))
        for asset in page.assets
    }
    log.debug("%s: cleanup=%s frame=%s rotation=%s", name, meta, frame is not None, angle)
    return result


def _worker_init(paths, *, options):
    """Picklable initializer: also works with macOS/Windows spawn workers."""
    import cv2
    import os

    conv = import_module("waraqa.book.convert")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(options.threads)
    cv2.setNumThreads(options.threads)
    conv._WORKER_MODELS = conv.load_models_from_paths(paths, threads=options.threads)
    conv.analyze_page = partial(analyze_turath_page, options=options)


@contextmanager
def _analysis_hooks(options):
    # Waraqa 0.1.2 has no public analyzer callback. Keep its protected conversion
    # pipeline and restore its module globals even when conversion raises.
    conv = import_module("waraqa.book.convert")
    with _LOCK:
        old_analyze, old_init = conv.analyze_page, conv._worker_init
        conv.analyze_page = partial(analyze_turath_page, options=options)
        conv._worker_init = partial(_worker_init, options=options)
        try:
            yield conv
        finally:
            conv.analyze_page, conv._worker_init = old_analyze, old_init


def convert_turath(inputs, out_dir, *, model_paths, options=PageOptions(), workers=1, **kwargs):
    """Run Turath analysis and keep Waraqa's native export formats and safeguards."""
    with _analysis_hooks(options) as conv:
        models = conv.load_models_from_paths(model_paths, threads=options.threads) if workers == 1 else None
        return conv.convert(inputs, out_dir, model_paths=model_paths, models=models, workers=workers, **kwargs)

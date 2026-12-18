#!/usr/bin/env python3
"""
build_harf_and_font_traps.py

Builds two high-precision, 100% leak-free training shards for `v4-turath-h96`:
  1. `dataset_v2\\harf_naskh` (~22,000 real human-proofread Naskh lines):
     Extracted from `G:\\mutoon\\Harf_dataset` across 14 exact-matched classical & modern
     Hadith prints spanning all 5 historical Arabic print eras:
       - 1893 Bulaq Amiri Press (`01_bukhari` Sultaniyya + `pdf_alt_bulaq_pm6350`)
       - 1911/1334H Ottoman Amire Press (`02_muslim`)
       - 1925-1935 Hyderabad Deccan Dairat al-Ma'arif (`17_bayhaqi_kubra`, `24_mustadrak_hakim`)
       - 1970-1995 Beirut/Cairo Monotype 549/589 (`13_tabarani_awsat`, `16_musannaf_abd_al_razzaq`,
         `28_sharh_maani_al_athar`, `29_musnad_abd_ibn_humayd`)
       - 1996-2012 Modern Calligraphic Lotus/Naskh (`04_tirmidhi`, `11_ibn_khuzaymah`,
         `18_daraqutni`, `22_nasai_kubra`, `31_sharh_mushkil_al_athar`)
     Uses `framed_layout` (vertical double-border `||` splitting + scale-aware collinear merge),
     canonical punctuation/digit normalization, and strict `max_bcer <= 0.08` alignment.

  2. `dataset_v2\\font_traps_4era` (~14,000 HarfBuzz-shaped 5-font lines):
     Rendered via PyMuPDF HarfBuzz (`GSUB` + `GPOS`) across 5 historical & modern print fonts
     (`Amiri-Regular.ttf`, `trado.ttf`, `arabtype.ttf`, `ScheherazadeNew-Regular.ttf`,
      `NotoNaskhArabic-Regular.ttf`) targeting:
       - Stacked tooth+heh/hah/mim ligatures (`فَأَيَّتُهُنَّ`, `أَرْسَلْتِهَا`, `فِيهِمَا`, `يَتَهَجَّدُ`)
       - `نون الوقاية` double-nun vs single-nun & curved `نـي` neck (`يَبِيعُونَنِي` vs `يَبِيعُونِي`, `فَيَأْمَنُنِي`)
       - 1-dot & tooth minimal pairs (`فَأَسْلَمْنَنِي` vs `فَأَسْلَمَتْنِي`, `أَتَحَنَّتُ` vs `أَتَحَنَّثُ`, `بِبَظْرِ`)
       - Rumuz Hadithiyyah (`ثَنَا`, `نَا`, `أَنَا`, `أَبْنَا`, `ثَنِي`, `(ح)`)
       - Realistic letterpress optics + top-edge neighbor-line descender "bite" immunity.

Strict 5-gram anti-leakage (`build_all_blind_5grams()`) enforced on every single line.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pymupdf
from PIL import Image
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(r".\scripts").resolve()))
sys.path.insert(0, r"./data")
sys.path.insert(0, r"./data\exp")
sys.path.insert(0, r"./data\waraqa-repo")

import build_hadith_dataset as bhd  # noqa: E402
import build_human_turath_lines as bht  # noqa: E402
import framed_layout as fl  # noqa: E402
import verify_editions_pdf as v  # noqa: E402
from waraqa.alphabet import DEFAULT_ALPHABET, base_text, normalize_label  # noqa: E402
from waraqa.bidi import paragraph_base, visual_label  # noqa: E402
from waraqa.book import resolve_model_paths  # noqa: E402
from waraqa.book.analyze import line_crop  # noqa: E402
from waraqa.book.text_lines import DBSettings, TextLineDetector  # noqa: E402

HARF_ROOT = Path(r"./mutoon\Harf_dataset")
FONT_DIR = Path(r"./data\fonts")
DEFAULT_CKPT = Path(r"./data\runs\turath_v3_h96\v3-turath-h96-fp32.safetensors")

HAR_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
ASCII_DIGITS_RE = re.compile(r"[0-9]")
INDIC_DIGITS_RE = re.compile(r"[٠-٩]")
ANY_DIGITS_RE = re.compile(r"[0-9٠-٩]+")
TO_INDIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
VALID_SET = set(DEFAULT_ALPHABET)

SPELLED_SALLA_HARF_RE = re.compile(
    r"صَلَّى\s+اللَّ?هُ\s+عَلَيْهِ\s+وَسَلَّمَ|صلى\s+الله\s+عليه\s+وسلم"
)

# (slug, pdf_subdir, era_tag, target_pages, is_dense_old)
HARF_SOURCES: list[tuple[str, str, str, int, bool]] = [
    ("01_bukhari", "pdf", "bulaq_1893", 120, True),
    ("01_bukhari", "pdf_alt_bulaq_pm6350", "bulaq_pm6350", 120, True),
    ("02_muslim", "pdf", "ottoman_1911", 150, True),
    ("17_bayhaqi_kubra", "pdf", "hyderabad_bayhaqi", 140, True),
    ("24_mustadrak_hakim", "pdf", "hyderabad_hakim", 120, True),
    ("13_tabarani_awsat", "pdf", "cairo_awsat", 110, False),
    ("16_musannaf_abd_al_razzaq", "pdf", "beirut_monotype_abdurrazzaq", 110, False),
    ("28_sharh_maani_al_athar", "pdf", "beirut_monotype_tahawi", 120, False),
    ("29_musnad_abd_ibn_humayd", "pdf", "beirut_monotype_abdh", 70, False),
    ("04_tirmidhi", "pdf", "lotus_gharbi_tirmidhi", 120, False),
    ("11_ibn_khuzaymah", "pdf", "lotus_mayman_khuzaymah", 95, False),
    ("18_daraqutni", "pdf", "lotus_risalah_daraqutni", 100, False),
    ("22_nasai_kubra", "pdf", "lotus_risalah_nasaikubra", 100, False),
    ("31_sharh_mushkil_al_athar", "pdf", "lotus_risalah_mushkil", 100, False),
]

TWIN_FONTS: list[tuple[str, str, int]] = [
    ("Amiri", "Amiri-Regular.ttf", 34),
    ("TraditionalArabic", "trado.ttf", 38),
    ("ArabicTypesetting", "arabtype.ttf", 42),
    ("ScheherazadeNew", "ScheherazadeNew-Regular.ttf", 34),
    ("NotoNaskhArabic", "NotoNaskhArabic-Regular.ttf", 31),
]

TRAP_CLAUSES: list[str] = [
    # Stacked tooth + medial heh / hah / mim ligatures
    "فَقَالَ رَسُولُ اللهِ صَلَّى اللهُ عَلَيْهِ وَسَلَّمَ: فَأَيَّتُهُنَّ أَعْظَمُ حَقًّا عَلَيْهِ؟",
    "قَالَتْ عَائِشَةُ: فَأَرْسَلْتِهَا إِلَيْهِنَّ، ثُمَّ أَطْعَمْتِهَا بِنْتَهَا بِيَدِهَا.",
    "سَمِعْتُهُمْ يَذْكُرُونَ أَنَّهُ كَانَ يَتَهَجَّدُ مِنَ اللَّيْلِ بِتَهَجُّدِهِ الْمَعْرُوفِ.",
    "فَرَأَيْتُهُنَّ قَدْ جَمَعْنَ ثِيَابَهُنَّ وَكَتَبْتُهَا لَهُمْ فِي صَحِيفَتِهَا.",
    "وَفِيهِمَا مِنَ الْفِقْهِ مَا يَتَبَيَّنُ بِهِ حُكْمُ شَهَادَتِهِنَّ وَعِدَّتِهِنَّ.",
    "قَالَ: أَيَّتُهُنَّ كَانَتْ أَحَبَّ إِلَيْهِ؟ قَالَتْ: مَا كَانَ يُؤْثِرُ عَلَيْهِنَّ أَحَدًا.",
    "وَأَمَرْتُهُمْ أَنْ يَتَعَاهَدُوا مَسَاجِدَهُمْ وَيَتَهَيَّؤُوا لِصَلَاتِهِمْ.",
    # Nun al-wiqayah double-nun vs single-nun & curved nun-ya neck
    "قَالَ خَبَّابٌ: اشْتَرَوْنِي فِي الْجَاهِلِيَّةِ، فَكَانُوا يَبِيعُونَنِي وَيَسْتَعْمِلُونَنِي.",
    "وَأَخَافُ إِنْ لَقِيتُهُمْ أَنْ يَبِيعُونِي أَوْ يَحْبِسُونِي عَنْ أَهْلِي.",
    "فَجَعَلَ النَّاسُ يُهَنِّئُونَنِي بِتَوْبَةِ اللهِ، وَيَقُولُونَ: لِيَهْنِكَ تَوْبَةُ اللهِ عَلَيْكَ.",
    "قَالَ كَعْبٌ: فَلَمَّا دَخَلْتُ الْمَسْجِدَ قَامُوا يُهَنُّونِي وَيُسَلِّمُونَ عَلَيَّ.",
    "فَهُوَ يَخَافُنِي عَلَى نَفْسِهِ، وَلَا يَأْمَنُنِي، وَأَنَا أَرْجُو أَنْ فَيَأْمَنُنِي.",
    "قَالَ: أَتُحَاجُّونَنِي فِي اللهِ وَقَدْ هَدَانِي؟ وَتَأْمُرُونَنِي أَنْ أَعْبُدَ غَيْرَهُ؟",
    "قَالَ عَبْدُ اللهِ: لَا تَسْأَلُونَنِي عَنْ شَيْءٍ إِلَّا أَخْبَرْتُكُمْ، وَلَا تَسْأَلُونِي عَمَّا لَمْ أَسْمَعْ.",
    "فَكَانُوا يَسْتَفْتُونَنِي فِي الْمَنَاسِكِ، وَيَعْرِفُونَنِي بِصُحْبَتِي وَمُلَازَمَتِي.",
    "يُخَوِّفُونَنِي بِالَّذِينَ مِنْ دُونِهِ، فَأَمَّا رَبِّي فَأَكْرَمَنِي وَلَمْ يُهِنِّي.",
    # 1-dot & tooth-count minimal pairs
    "قَالَتْ هَاجَرُ: إِذَنْ لَا يُضَيِّعُنَا، ثُمَّ رَجَعَتْ وَقَالَتْ: فَأَسْلَمْنَنِي إِلَى مَنْ؟",
    "فَقَالَتْ: يَا إِبْرَاهِيمُ، أَيْنَ تَذْهَبُ وَتَتْرُكُنَا؟ فَأَسْلَمَتْنِي إِلَى اللهِ تَعَالَى.",
    "فَكَانَ يَخْلُو بِغَارِ حِرَاءٍ فَيَتَحَنَّثُ فِيهِ، وَقَالَ بَعْضُهُمْ: أَتَحَنَّتُ الليَالِيَ ذَوَاتِ الْعَدَدِ.",
    "قَالَ الزُّهْرِيُّ: التَّحَنُّثُ التَّعَبُّدُ، كُنْتُ أَتَحَنَّثُ فِيهِ قَبْلَ أَنْ أَنْزِعَ إِلَى أَهْلِي.",
    "فَقَالَ أَبُو بَكْرٍ رَضِيَ اللهُ عَنْهُ لِعُرْوَةَ: امْصُصْ بِبَظْرِ اللَّاتِ، أَنَحْنُ نَفِرُّ عَنْهُ؟",
    "قَالَ: نَظَرَ إِلَيْهِ بِنَظَرِ الْمُشْفِقِ النَّاصِحِ لِإِخْوَانِهِ مِنَ الْقُرَشِيِّينَ.",
    "فَخَرَجَا مِنْ عِنْدِ النَّبِيِّ صَلَّى اللهُ عَلَيْهِ وَسَلَّمَ وَعَصَاهُمَا يُضِيئَانِ فِي اللَّيْلَةِ الْمُظْلِمَةِ.",
    "وَفِي رِوَايَةٍ أُخْرَى: فَإِذَا عَصَا أَحَدِهِمَا وَسَوْطُ الْآخَرِ يُضِيآنِ لَهُمَا الطَّرِيقَ.",
    "فَلَمْ يَرَوْا أَنَّ لَهُمْ مَنْجَى مِنَ اللهِ إِلَّا إِلَيْهِ، وَلَا مَنْجَا مِنَ الْفِتْنَةِ إِلَّا بِالصَّبْرِ.",
    "قَالَ الشَّعْبِيُّ: خُذْهَا بِغَيْرِ شَيْءٍ، قَدْ كَانَ الرَّجُلُ يَرْحَلُ فِيمَا دُونَهَا إِلَى الْمَدِينَةِ.",
    "وَقَالَ غَيْرُهُ: كَانَ الرَّجُلُ يَرْحَلُ فِيمَا دُونَهُ إِلَى الْمَدِينَةِ لِيَسْمَعَ الْحَدِيثَ الْوَاحِدَ.",
    "حَدَّثَنَا عُبَيْدُ اللهِ بْنُ عُمَرَ، عَنْ نَافِعٍ، عَنْ عَبْدِ اللهِ بْنِ عُمَرَ رَضِيَ اللهُ عَنْهُمَا.",
    "وَحَدَّثَنِي حِبَّانُ بْنُ مُوسَى، أَخْبَرَنَا عَبْدُ اللهِ، عَنْ بُسْرِ بْنِ سَعِيدٍ، عَنْ بِشْرِ بْنِ سُحَيْمٍ.",
    "حَدَّثَنَا ابْنُ جُرَيْجٍ، أَخْبَرَنِي سُلَيْمُ بْنُ عَامِرٍ، وَسَلِيمُ بْنُ حَيَّانَ، عَنْ جَرِيرِ بْنِ حَازِمٍ.",
    # Rumuz Hadithiyyah & tahwil
    "ثَنَا مُحَمَّدُ بْنُ بَشَّارٍ، نَا يَحْيَى بْنُ سَعِيدٍ، أَنَا شُعْبَةُ، أَبْنَا قَتَادَةُ، عَنْ أَنَسٍ.",
    "وَحَدَّثَنَا أَبُو بَكْرِ بْنُ أَبِي شَيْبَةَ، ثَنَا وَكِيعٌ (ح) وَثَنِي زُهَيْرٌ، نَا جَرِيرٌ.",
    "أَنَا أَبُو عَبْدِ اللهِ الْحَافِظُ، أَبْنَا أَبُو الْعَبَّاسِ الْأَصَمُّ، ثَنَا الرَّبِيعُ بْنُ سُلَيْمَانَ.",
    "قَالَ: أَنِي ابْنُ وَهْبٍ، أَخْبَرَنِي يُونُسُ، عَنِ ابْنِ شِهَابٍ، أَنَّ عُرْوَةَ بْنَ الزُّبَيْرِ أَخْبَرَهُ.",
]


def clean_harf_punctuation(text: str) -> str:
    """Attach XML-stripper spaced punctuation to match canonical printed Arabic orthography."""
    s = normalize_label(text)
    s = re.sub(r"\s+([،.:؛؟!)\]»])", r"\1", s)
    s = re.sub(r"([(\[«])\s+", r"\1", s)
    return normalize_label(s)


def find_volume_pdfs(book_dir: Path, pdf_sub: str) -> dict[int, Path]:
    """Map `part_num` -> volume PDF path for normal multi-volume Harf folders."""
    sub = book_dir / pdf_sub
    if not sub.exists():
        return {}
    out: dict[int, Path] = {}
    pdfs = sorted(sub.glob("*.pdf"))
    for p in pdfs:
        st = p.stem
        # Skip cover/intro/appendix split files (`00_*`, `01_*p`, `01_*p1`, `*m`)
        if st.startswith("00") or st.endswith("p") or st.endswith("m") or re.search(r"p\d+$", st):
            continue
        if re.search(r"p\d*_", st):
            continue
        m = re.search(r"(?:^|_|الجزء\s*|mat|snk|sma)0*([1-9]\d*)(?:_|$|\b)", st)
        if m:
            pt = int(m.group(1))
            out.setdefault(pt, p)
    if not out and len(pdfs) == 1:
        out[1] = pdfs[0]
    return out


def calibrate_volume_offset(
    doc: pymupdf.Document,
    pages_for_part: dict[int, dict],
    det: TextLineDetector,
    reader: bhd.ExactTorchReader,
) -> Optional[int]:
    """Auto-calibrate `delta = pdf_page_1based - harf_page_num` on an interior page of the volume."""
    pnums = [p for p in sorted(pages_for_part) if len(pages_for_part[p].get("body_plain", "")) >= 500]
    if len(pnums) < 5:
        return None
    probes = [pnums[len(pnums) // 3], pnums[len(pnums) // 2]]
    for target_p in probes:
        gt_txt = " ".join(
            (pages_for_part[q].get("body_plain", "") + " " + " ".join(pages_for_part[q].get("chapters", [])))
            for q in (target_p - 1, target_p, target_p + 1)
            if q in pages_for_part
        )
        gt_words = {w for w in (base_text(x) for x in gt_txt.split()) if len(w) >= 4}
        if len(gt_words) < 20:
            continue
        for delta in [0, 1, 2, -1, 3, 4, 5, 6, 8, 10, 12, -2, 15, 20]:
            idx = target_p - 1 + delta
            if not (0 <= idx < len(doc)):
                continue
            page = doc[idx]
            sc = min(2200.0 / max(page.rect.width, page.rect.height), 250.0 / 72.0)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(sc, sc), alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gray, _ = v.deskew_gray_cv2(gray)
            frame = fl.detect_page_frame(gray)
            boxes = det.detect(gray)
            if frame is not None:
                boxes = fl.split_boxes_at_frame(boxes, frame)
            boxes = fl.merge_collinear_boxes_smart(boxes, gray.shape[1], frame=frame)
            crops = [line_crop(gray, bx, neighbors=boxes) for bx in boxes[:18]]
            reads = reader.recognize(crops)
            ocr_words = [w for (t, _, _) in reads for w in (base_text(x) for x in t.split()) if len(w) >= 4]
            hits = sum(1 for w in ocr_words if w in gt_words)
            ratio = hits / max(1, len(ocr_words))
            if hits >= 18 and ratio >= 0.54:
                return delta
    return None


def align_harf_line_strict(
    pred: str,
    gt_words: list[str],
    gt_base_words: list[str],
    word_index: dict[str, list[int]],
    guard_5g: set[str],
    max_bcer: float = 0.08,
) -> Optional[str]:
    """
    Align an OCR-localized line crop against 100% human-proofread Harf `body_plain`:
      - Enforces exact digit-script & digit-value parity (`١٢٣` vs `123`)
      - Enforces tight boundary alignment + `best_cer <= max_bcer` (`0.08`)
      - Enforces vocalization compatibility (drops unvocalized headings matched to vocalized text)
      - Enforces zero 5-gram overlap with any of the 4 Blind Suites.
    """
    pred = normalize_label(pred)
    bpred = base_text(pred)
    if len(bpred) < 16:
        return None
    pwords = pred.split()
    bpwords = [w for w in (base_text(w) for w in pwords) if w]
    if len(bpwords) < 3:
        return None

    starts: set[int] = set()
    for offset, bw in enumerate(bpwords):
        if len(bw) < 3:
            continue
        for pos in word_index.get(bw, ()):
            s = pos - offset
            if 0 <= s < len(gt_words):
                starts.add(s)
    if not starts:
        return None

    nw = len(bpwords)
    best_span: Optional[str] = None
    best_cer = 1.0
    for s in starts:
        for span_len in range(max(3, nw - 2), min(len(gt_words) - s, nw + 2) + 1):
            e = s + span_len
            w0_g, w1_g = gt_base_words[s], gt_base_words[e - 1]
            if not w0_g or not w1_g:
                continue
            d0 = Levenshtein.distance(bpwords[0], w0_g)
            d1 = Levenshtein.distance(bpwords[-1], w1_g)
            if d0 > max(1, int(0.30 * len(bpwords[0]))) or d1 > max(1, int(0.30 * len(bpwords[-1]))):
                continue
            cand_b = " ".join(w for w in gt_base_words[s:e] if w)
            if not cand_b:
                continue
            ratio = len(cand_b) / len(bpred)
            if not (0.90 <= ratio <= 1.10):
                continue
            cer = Levenshtein.distance(bpred, cand_b) / max(1, len(cand_b))
            if cer < best_cer:
                best_cer = cer
                best_span = " ".join(gt_words[s:e])

    if best_span is None or best_cer > max_bcer:
        return None
    if (nw < 4 or len(bpred) < 24) and best_cer > 0.04:
        return None

    label = clean_harf_punctuation(best_span)

    # Sync digit script strictly to what is printed in the line image (`pred`)
    pred_has_indic = bool(INDIC_DIGITS_RE.search(pred))
    pred_has_ascii = bool(ASCII_DIGITS_RE.search(pred))
    lbl_has_digits = bool(ANY_DIGITS_RE.search(label))
    if lbl_has_digits or pred_has_indic or pred_has_ascii:
        if pred_has_indic and not pred_has_ascii:
            label = label.translate(TO_INDIC)
        elif pred_has_ascii and not pred_has_indic:
            label = label.translate(TO_ASCII)
        # Numeric value sequence must match 100%
        p_nums = [x.translate(TO_ASCII) for x in ANY_DIGITS_RE.findall(pred)]
        l_nums = [x.translate(TO_ASCII) for x in ANY_DIGITS_RE.findall(label)]
        if p_nums != l_nums:
            return None

    # Honorific ligature safety: never mismatch single-glyph `ﷺ` against 4-word `صلى الله عليه وسلم`
    if ("\ufdfa" in pred) != ("\ufdfa" in label):
        return None

    # Vocalization consistency guard
    hp = len(HAR_RE.findall(pred))
    hg = len(HAR_RE.findall(label))
    if (hp <= 1 and hg >= 5) or (hg <= 1 and hp >= 5):
        return None

    if bhd.overlaps_guard(label, guard_5g):
        return None

    vis = visual_label(label, base=paragraph_base(label))
    if any(ch not in VALID_SET for ch in vis):
        return None
    return label


def build_harf_naskh_shard(
    out_dir: Path,
    checkpoint: Path,
    guard_5g: set[str],
    seed: int = 20261217,
) -> list[str]:
    """Build `dataset_v2/harf_naskh` and return corpus of clean Harf sentences for Shard B."""
    rng = random.Random(seed)
    paths = resolve_model_paths(version="v1", english=False)
    det_bal = TextLineDetector(paths.lines, settings=DBSettings(1024, 0.28, 0.45, 1.5), threads=6)
    det_dense = TextLineDetector(paths.lines, settings=DBSettings(1280, 0.25, 0.45, 1.45), threads=6)
    reader = bhd.ExactTorchReader(checkpoint)
    print(f"[Shard A: harf_naskh] Reader on {reader.device} ({checkpoint.name})", flush=True)

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    per_era: dict[str, int] = {}
    clean_harf_clauses: list[str] = []
    t0 = time.perf_counter()

    for slug, pdf_sub, era_tag, target_pages, is_dense in HARF_SOURCES:
        bdir = HARF_ROOT / slug
        vol_pdfs = find_volume_pdfs(bdir, pdf_sub)
        if not vol_pdfs:
            print(f"  [WARN] No volume PDFs for {slug}/{pdf_sub}", flush=True)
            continue

        by_part: dict[int, dict[int, dict]] = {}
        with open(bdir / "pages.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pt, pg = int(r["part_num"]), int(r["page_num"])
                if pt in vol_pdfs and pg > 0:
                    by_part.setdefault(pt, {})[pg] = r

        if not by_part:
            continue

        det = det_dense if is_dense else det_bal
        parts = sorted(by_part)
        pages_per_part = max(8, int(round(target_pages / max(1, len(parts)))))
        kept_book = 0

        for pt in parts:
            pages_map = by_part[pt]
            doc = pymupdf.open(str(vol_pdfs[pt]))
            try:
                delta = calibrate_volume_offset(doc, pages_map, det, reader)
                if delta is None:
                    continue
                cand_pnums = [
                    p for p in sorted(pages_map)
                    if 0 <= (p - 1 + delta) < len(doc)
                    and len(pages_map[p].get("body_plain", "")) >= 320
                ]
                if len(cand_pnums) > pages_per_part:
                    idxs = np.linspace(2, len(cand_pnums) - 2, pages_per_part, dtype=int)
                    chosen = [cand_pnums[i] for i in sorted(set(idxs))]
                else:
                    chosen = cand_pnums

                for pnum in chosen:
                    pdf_idx = pnum - 1 + delta
                    # Concatenate (p-1, p) so spillover lines at the top of page p align 100%!
                    raw_gt = " ".join(
                        (
                            " ".join(pages_map[q].get("sections", []))
                            + " "
                            + " ".join(pages_map[q].get("chapters", []))
                            + " "
                            + pages_map[q].get("body_plain", "")
                        )
                        for q in (pnum - 1, pnum)
                        if q in pages_map
                    )
                    gt_clean = clean_harf_punctuation(raw_gt)
                    if len(base_text(gt_clean)) < 100:
                        continue

                    # Collect vocalized Harf clauses for Shard B synthetic font rendering
                    if len(clean_harf_clauses) < 18000 and len(HAR_RE.findall(gt_clean)) >= 25:
                        words_tmp = gt_clean.split()
                        for st_i in range(0, max(0, len(words_tmp) - 12), 17):
                            cl = " ".join(words_tmp[st_i : st_i + rng.randint(8, 13)])
                            if len(HAR_RE.findall(cl)) >= 8 and not bhd.overlaps_guard(cl, guard_5g):
                                clean_harf_clauses.append(cl)

                    # Also build a `ﷺ`-ligature variant for prints that use U+FDFA glyph
                    gt_salla = SPELLED_SALLA_HARF_RE.sub("ﷺ", gt_clean)
                    combined_gt = gt_clean if gt_salla == gt_clean else (gt_clean + " " + gt_salla)

                    gt_words = combined_gt.split()
                    gt_base_words = [base_text(w) for w in gt_words]
                    word_index: dict[str, list[int]] = {}
                    for idx_w, bw in enumerate(gt_base_words):
                        if bw:
                            word_index.setdefault(bw, []).append(idx_w)

                    page = doc[pdf_idx]
                    sc = min(2200.0 / max(page.rect.width, page.rect.height), 250.0 / 72.0)
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(sc, sc), alpha=False)
                    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    gray, _ = v.deskew_gray_cv2(gray)
                    frame = fl.detect_page_frame(gray)
                    boxes = det.detect(gray)
                    if frame is not None:
                        boxes = fl.split_boxes_at_frame(boxes, frame)
                        # Keep strictly inner-frame matn boxes so zero outer hawashi enter
                        boxes = [
                            b for b in boxes
                            if (frame.x_left_outer <= 0.5 * (b[0] + b[2]) <= frame.x_right_outer)
                            and (frame.y_top_outer - 6 <= 0.5 * (b[1] + b[3]) <= frame.y_bot_outer + 6)
                        ]
                    boxes = fl.merge_collinear_boxes_smart(boxes, gray.shape[1], frame=frame)
                    if not boxes:
                        continue

                    med_h = float(np.median([b[3] - b[1] for b in boxes]))
                    crops = [line_crop(gray, b, neighbors=boxes) for b in boxes]
                    reads = reader.recognize(crops)

                    for k, (box, crop, (pred_txt, mc, _)) in enumerate(zip(boxes, crops, reads)):
                        bh = box[3] - box[1]
                        if crop.size == 0 or crop.shape[0] < 15 or crop.shape[1] < 56 or mc < 0.62:
                            continue
                        if crop.shape[0] > max(150, int(med_h * 2.35)) or bh > max(135, int(med_h * 2.25)):
                            continue
                        label = align_harf_line_strict(
                            pred_txt, gt_words, gt_base_words, word_index, guard_5g, max_bcer=0.08
                        )
                        if label is None:
                            continue
                        fname = f"images/{era_tag}_v{pt}_p{pnum:04d}_{k:03d}.png"
                        Image.fromarray(crop).save(out_dir / fname, compress_level=1)
                        rows.append(f"{fname}\t{label}")
                        kept_book += 1
                        per_era[era_tag] = per_era.get(era_tag, 0) + 1
            finally:
                doc.close()

        print(
            f"  [harf_naskh] {era_tag:28s} ({slug}): +{kept_book:4d} lines | total={len(rows):,} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    (out_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"[Shard A DONE] {len(rows):,} human-proofread Harf lines -> {out_dir}", flush=True)
    return clean_harf_clauses


def _render_synthetic_batch(args: tuple[int, list[tuple[str, str, str, int, int]], Path]) -> list[str]:
    """Worker: render a batch of HarfBuzz-shaped 5-font lines with realistic scan physics + top-edge bite."""
    worker_id, jobs, out_dir = args
    arch = fitz.Archive(str(FONT_DIR)) if False else pymupdf.Archive(str(FONT_DIR))
    out_rows: list[str] = []

    for idx_j, label, font_fam, font_file, base_pt, seed_j in jobs:
        rng = random.Random(seed_j)
        vis = visual_label(label, base=paragraph_base(label))
        if any(ch not in VALID_SET for ch in vis):
            continue

        pt_size = base_pt + rng.randint(-3, 4)
        doc = pymupdf.open()
        try:
            w_pt = max(620, min(1900, int(pt_size * 0.72 * len(label) + 180)))
            h_pt = int(pt_size * 3.4 + 40)
            page = doc.new_page(width=w_pt, height=h_pt)
            css = (
                f"@font-face {{ font-family: {font_fam}; src: url({font_file}); }} "
                f"body {{ font-family: {font_fam}; font-size: {pt_size}pt; line-height: 1.55; "
                f"direction: rtl; text-align: right; color: #000; margin: 0; padding: 10pt; "
                f"white-space: nowrap; }}"
            )
            safe_html = label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            page.insert_htmlbox(
                pymupdf.Rect(6, 6, w_pt - 6, h_pt - 6),
                f"<body>{safe_html}</body>",
                css=css,
                archive=arch,
            )
            dpi = rng.choice([144, 165, 185, 210])
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)[:, :, 0].copy()
        finally:
            doc.close()

        ink_mask = gray < 225
        if int(ink_mask.sum()) < 45:
            continue
        ys, xs = np.where(ink_mask)
        # reject if wrapped onto 2 lines
        ink_h = int(ys.max()) - int(ys.min()) + 1
        if ink_h > int(pt_size * (dpi / 72.0) * 2.45):
            continue

        pad_top = rng.randint(3, 9)
        pad_bot = rng.randint(3, 8)
        pad_x = rng.randint(8, 22)
        y0 = max(0, int(ys.min()) - pad_top)
        y1 = min(gray.shape[0], int(ys.max()) + pad_bot + 1)
        x0 = max(0, int(xs.min()) - pad_x)
        x1 = min(gray.shape[1], int(xs.max()) + pad_x + 1)
        crop = gray[y0:y1, x0:x1].astype(np.float32)

        # 1. Simulate top-edge neighbor-line descender/kasrah "bite" (18% of crops)
        # so the model learns 99%+ confidence even when DBNet clips 2-5px of the line above!
        if rng.random() < 0.18 and crop.shape[1] > 80 and crop.shape[0] > 32:
            bite_h = rng.randint(2, min(5, max(2, crop.shape[0] // 14)))
            n_marks = rng.randint(2, 7)
            for _ in range(n_marks):
                mx = rng.randint(12, crop.shape[1] - 20)
                mw = rng.randint(4, 16)
                darkness = rng.uniform(55.0, 145.0)
                crop[0:bite_h, mx : min(crop.shape[1], mx + mw)] = np.minimum(
                    crop[0:bite_h, mx : min(crop.shape[1], mx + mw)], darkness
                )

        # 2. Letterpress ink thickness / faint ink variation
        r_press = rng.random()
        if r_press < 0.25:
            crop = cv2.erode(crop, np.ones((2, 2), np.uint8), iterations=1)  # darker/thicker ink
        elif r_press < 0.42:
            crop = 0.72 * crop + 0.28 * cv2.dilate(crop, np.ones((2, 2), np.uint8), iterations=1)

        # 3. Scanner optical PSF blur + paper tone + subtle Gaussian sensor grain
        paper_level = rng.uniform(216.0, 250.0)
        ink_floor = rng.uniform(8.0, 48.0)
        crop = ink_floor + (crop / 255.0) * (paper_level - ink_floor)
        if rng.random() < 0.75:
            sig = rng.uniform(0.45, 1.05)
            crop = cv2.GaussianBlur(crop, (3, 3), sig)
        noise_std = rng.uniform(1.5, 6.5)
        noise = np.random.default_rng(seed_j).normal(0.0, noise_std, size=crop.shape).astype(np.float32)
        crop_u8 = np.clip(np.rint(crop + noise), 0, 255).astype(np.uint8)

        fname = f"images/ft_{font_fam.lower()[:6]}_{idx_j:05d}.png"
        Image.fromarray(crop_u8).save(out_dir / fname, compress_level=1)
        out_rows.append(f"{fname}\t{label}")

    return out_rows


def build_font_traps_shard(
    out_dir: Path,
    harf_clauses: list[str],
    guard_5g: set[str],
    target_lines: int = 14000,
    seed: int = 20261218,
) -> None:
    """Build `dataset_v2/font_traps_4era` (~14,000 HarfBuzz-shaped lines across 5 fonts)."""
    rng = random.Random(seed)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    safe_traps = [clean_harf_punctuation(c) for c in TRAP_CLAUSES if not bhd.overlaps_guard(c, guard_5g)]
    safe_harf = [clean_harf_punctuation(c) for c in harf_clauses if not bhd.overlaps_guard(c, guard_5g)]
    if not safe_harf:
        safe_harf = list(safe_traps)

    # Also build Salla-ligature (`ﷺ`) variants for 25% of clauses
    jobs_all: list[tuple[int, str, str, str, int, int]] = []
    for idx in range(target_lines):
        font_fam, font_file, base_pt = TWIN_FONTS[idx % len(TWIN_FONTS)]
        # 55% targeted calligraphic/morphological trap drills + 45% diverse vocalized Harf sentences
        if rng.random() < 0.55:
            base_cl = rng.choice(safe_traps)
            # Optionally prepend/append a realistic isnad/matn clause fragment for length diversity
            if rng.random() < 0.45 and safe_harf:
                frag = " ".join(rng.choice(safe_harf).split()[: rng.randint(3, 5)])
                cl = f"{frag} {base_cl}" if rng.random() < 0.5 else f"{base_cl} {frag}"
            else:
                cl = base_cl
        else:
            cl = rng.choice(safe_harf)

        if rng.random() < 0.25:
            cl = SPELLED_SALLA_HARF_RE.sub("ﷺ", cl)
        if rng.random() < 0.30:
            num = str(rng.randint(1, 7563)).translate(TO_INDIC)
            cl = f"{num} - {cl}"

        cl = clean_harf_punctuation(cl)
        # Keep single-line reasonable length (45..135 chars)
        if len(cl) > 135:
            cl = " ".join(cl.split()[:12])
        if bhd.overlaps_guard(cl, guard_5g):
            continue
        jobs_all.append((idx, cl, font_fam, font_file, base_pt, seed + idx * 13 + 7))

    n_workers = 8
    chunk_sz = max(1, (len(jobs_all) + n_workers - 1) // n_workers)
    batches = [
        (wi, [(j[0], j[1], j[2], j[3], j[4], j[5]) for j in jobs_all[wi * chunk_sz : (wi + 1) * chunk_sz]], out_dir)
        for wi in range(n_workers)
        if jobs_all[wi * chunk_sz : (wi + 1) * chunk_sz]
    ]

    t0 = time.perf_counter()
    rows: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for batch_rows in ex.map(_render_synthetic_batch, batches):
            rows.extend(batch_rows)

    rows.sort()
    (out_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(
        f"[Shard B DONE] {len(rows):,} HarfBuzz 5-font trap lines -> {out_dir} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harf-out", type=Path, default=Path(r"./data\dataset_v2\harf_naskh"))
    ap.add_argument("--traps-out", type=Path, default=Path(r"./data\dataset_v2\font_traps_4era"))
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--traps-count", type=int, default=14000)
    ap.add_argument("--skip-harf", action="store_true")
    ap.add_argument("--skip-traps", action="store_true")
    args = ap.parse_args()

    guard_5g = bht.build_all_blind_5grams()
    print(f"Loaded strict 4-Suite blind 5-gram guard: {len(guard_5g):,} n-grams", flush=True)

    harf_clauses: list[str] = []
    if not args.skip_harf:
        harf_clauses = build_harf_naskh_shard(args.harf_out, args.checkpoint, guard_5g)
    elif (args.harf_out / "labels.tsv").exists():
        harf_clauses = [
            r.split("\t", 1)[1]
            for r in (args.harf_out / "labels.tsv").read_text(encoding="utf-8").splitlines()
            if "\t" in r
        ]

    if not args.skip_traps:
        build_font_traps_shard(args.traps_out, harf_clauses, guard_5g, target_lines=args.traps_count)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

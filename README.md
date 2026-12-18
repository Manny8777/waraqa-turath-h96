# `waraqa-turath-h96` — High-Resolution Classical Arabic & Hadith Turath OCR

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-manny8777%2Fwaraqa--turath--h96-yellow)](https://huggingface.co/manny8777/waraqa-turath-h96)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Project: hadith.dev](https://img.shields.io/badge/Project-hadith.dev-1d5b4c)](https://hadith.dev)

Open-source training code, grayscale heritage scan preprocessing, framed-margin layout post-processing, and evaluation suite for **[`waraqa-turath-h96`](https://huggingface.co/manny8777/waraqa-turath-h96)** — a high-resolution (**`H = 96`**, **`33.1M` params**, **`64.1 MB` FP16 ONNX**) neural CTC line reader specialized for **classical Arabic (*Turath*), Hadith collections, Fiqh texts, and densely vocalized (*full-tashkeel*) printed books**.

Scaled up and domain-finetuned from [`ieasybooks/waraqa`](https://github.com/ieasybooks/waraqa) (`Apache-2.0`) by **[Al-Jami' (`hadith.dev`)](https://hadith.dev)**, where it was used to verify and collate **29+ major Hadith print editions** (~300,000 narrations) directly against scanned PDF volumes.

---

## Visual Before & After on Unseen Classical Scans

![Before vs After Classical Line Reading](assets/01_before_after_ocr_lines.png)

![Before vs After 1893 Bulaq Framed Layout & Grayscale Cleaning](assets/02_before_after_bulaq_framed_layout.png)

---

## What's Inside This Repository

| Path | Purpose |
|---|---|
| [`src/waraqa_turath/reader.py`](src/waraqa_turath/reader.py) | 2-line auto-downloading drop-in loader for `waraqa-turath-h96.onnx` + optional visual-gated `CharLM6` CTC beam decoder |
| [`src/waraqa_turath/page_clean.py`](src/waraqa_turath/page_clean.py) | **Zero-binarization 8-bit grayscale scan cleaner**: dark scan-border/gutter masking, cubic spine-curvature dewarping, background illumination normalization, and nuqat-preserving micro-dust despeckle |
| [`src/waraqa_turath/framed_layout.py`](src/waraqa_turath/framed_layout.py) | **Framed-margin & Matn+Sharh layout post-processor**: splits DBNet boxes crossing Bulaq/Ottoman double-rule frames (`\|\|`), separates side-margin *hawashi* from inner *matn*, and fixes scale-aware line merging |
| [`train/train_turath_h96.py`](train/train_turath_h96.py) | `Net2WiderNet` architecture scaling (`H=64→96`, `d=384→512`, `L=6→10`), multi-era sampling, 18% upper-line descender bite augmentation, Model Soup averaging, and FP16 ONNX export |
| [`train/build_harf_and_font_traps.py`](train/build_harf_and_font_traps.py) | Dataset builder + 5-font HarfBuzz calligraphic Naskh ligature & 1-dot hard-trap synthesizer |
| [`benchmarks/`](benchmarks/) | Objective 88-page Human-GT Classical Turath leaderboard & upstream Waraqa 7-dataset results (`0%` pseudo-GT, `0%` overlap) |

---

## Quickstart

```bash
pip install waraqa huggingface_hub opencv-python-headless pillow numpy
pip install -e .
```

```python
from waraqa_turath import load_turath_reader, clean_turath_page_gray

reader = load_turath_reader()  # auto-downloads waraqa-turath-h96.onnx from Hugging Face
print(reader.read("line_crop.png").text)
```

---

## Benchmark Summary (88 Human-Verified Blind Classical Pages)

| Model | Size | **Pooled 65p Strict CER** *(w/ tashkeel)* | **Pooled 65p Base CER** | **Seemorg Full-Tashkeel 20** *(32% harakat, Base / Strict)* | **Gold-24 Hadith 1-Dot Audit** | **Speed** *(RTX 4080S)* |
|---|---:|---:|---:|---:|---:|---:|
| **`waraqa-turath-h96` (+LM6 +FramedLayout)** | **`64.1 MB`** | **`4.05%`** | **`0.60%`** | **`0.57%` / `4.54%`** | **`23 / 24` (`95.8%`)** | **`0.21 s/p`** |
| Stock `Waraqa v1` | `24.3 MB` | `7.81%` | `4.62%` | `7.64%` / `10.37%` | `12 / 24` (`50.0%`) | `0.11 s/p` |
| `Nuqta-4B` (`Q8_0`) | `5.51 GB` | `9.08%` | `1.93%` | `4.49%` / `9.65%` | `18 / 24` (`75.0%`) | `6.13 s/p` |
| `dots.ocr` (`Q8_0`) | `4.42 GB` | `16.34%` | `5.58%` | `9.33%` / `24.66%` | `12 / 24` (`50.0%`) | `4.39 s/p` |
| `PaddleOCR-VL-1.6` | `1.82 GB` | `29.00%` | `13.85%` | `28.80%` / `47.77%` | `1 / 24` (`4.2%`) | `2.44 s/p` |

---

## Contributing & Community Roadmap

We actively welcome PRs, issues, and benchmark contributions from anyone working on Arabic heritage digitization! High-impact areas open for contribution:

1. **Multi-Domain Replay (`Turath + Modern`):** Mixing ~10–15% modern sans-serif / slide fonts alongside classical Naskh prints so a single `H=96` checkpoint tops both heritage prints and modern PowerPoint/news benchmarks.
2. **DBNet Vertical Y-Gap & Bowed-Spine Line Detection:** Catching rare middle lines skipped by DBNet when dense harakat or tight leading compresses inter-line whitespace.
3. **19th-Century Lithograph & Maghribi Print Adaptation:** Expanding training crops to Moroccan/Indian lithographs (*tab' hajari*) and Uthmani Qur'anic quotations (`الرسم العثماني`).
4. **Hard Failure Line Submissions:** Found a printed classical Arabic line where `waraqa-turath-h96` misreads a dot or ligature? Open an Issue with the cropped line PNG + literal printed text so we can add it to the public hard-trap regression suite!

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for guidelines.

---

## Acknowledgements & License

- Built upon [`ieasybooks/waraqa`](https://github.com/ieasybooks/waraqa) by **Ali Fadel (`@alihfadel`)** and contributors (`Apache-2.0`).
- Developed by **[Al-Jami' — `hadith.dev`](https://hadith.dev)**, a non-profit open research platform for the Prophetic Sunnah.
- Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

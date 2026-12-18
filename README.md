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

## Quickstart — standalone CLI

Python 3.10+ is required. The CLI is a separate executable, built on Waraqa 0.1.2
for detection, PDF processing, and exports. It does not require the Rust project.

```bash
python -m pip install -e .
waraqa-turath --help
waraqa-turath example.pdf
```

The reader and auxiliary models download automatically and are cached for offline use.
The default book output directory is `example-turath/` (separate from stock Waraqa).
It contains TXT, Markdown, DOCX, EPUB, HTML, JSONL, page JSON, assets, and a
searchable PDF when the upstream exporter can generate one.

```bash
# Download the models once, then work offline
waraqa-turath --download
waraqa-turath example.pdf --offline

# Process a range of pages with multiple CPU worker processes
waraqa-turath example.pdf --pages 1-50 --workers 4 --threads 1 -o results

# Use a local reader and auxiliary models (flat or book/ directory)
waraqa-turath example.pdf --model /path/to/waraqa-turath-h96.onnx --model-dir /path/to/models --offline

# Whole-page images; omit --page for individual text line images
waraqa-turath --page scan.png
waraqa-turath line_crop.png

# Use FP32 weights if FP16 is unsupported by the runtime
waraqa-turath example.pdf --fp32

# Compare the same H96 reader without the additional Turath processing
waraqa-turath example.pdf --no-clean --no-framed-layout --no-reorder -o baseline
```

### Switches

| Option | Effect |
|---|---|
| `--pages 1-20,25` | Select physical PDF pages (1-based) |
| `-o / --out` | Output directory |
| `--workers N`, `--threads N` | Worker processes and ONNX threads per worker |
| `--no-clean` | Disable all scan cleanup, including dewarping |
| `--no-borders` | Skip dark scanner-edge/gutter masking |
| `--no-illumination` | Skip grayscale background normalization |
| `--no-despeckle` | Keep tiny isolated pixel components |
| `--no-dewarp` | Skip curved-baseline correction |
| `--no-framed-layout` | Disable frame detection, splitting, and framed ordering |
| `--no-merge` | Skip collinear merging of framed text boxes |
| `--no-reorder` | Keep upstream reading order/roles |
| `--no-english` | Disable secondary English OCR |
| `--page-breaks` | Preserve physical page breaks in supported book formats |
| `--page-separator TEMPLATE` | TXT page separator; empty string disables it |
| `--model`, `--model-dir`, `--layout-model` | Local model paths |
| `--fp32`, `--offline`, `--download` | Model precision, cache-only operation, prefetch |
| `--no-crop`, `--no-split` | Line-image recognition only |
| `--verbose` | Debug logs (including applied preprocessing) |

The page pipeline cleans the grayscale image, auto-orients, dewarps, splits and
merges framed lines before recognition, and applies Turath reading-order
corrections after analysis. Merging is restricted to framed non-spread pages
to reduce accidental merges in tables and poetry. Dewarped boxes are mapped
back to the original image with conservative rectangular bounds (searchable text
alignment on highly curved pages is approximate). Original PDFs are never modified.

**Limitations:** The optional CharLM6 decoder mentioned in the benchmark is not
included as an inference implementation in this repository; this CLI uses
Waraqa's existing CTC decoding and does not claim the full +LM6 benchmark
accuracy. The book pipeline uses version-specific Waraqa 0.1.2 hooks because
upstream does not expose a public page-analyzer callback. Do not run stock
Waraqa conversions concurrently in the same Python process as this adapter.
The CLI can also be invoked with `python -m waraqa_turath`.

### Python API

```python
from waraqa_turath import load_turath_reader

reader = load_turath_reader()
print(reader.read("line_crop.png"))
```

Tests: `python -m pip install -e '.[test]'` followed by `python -m pytest`.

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

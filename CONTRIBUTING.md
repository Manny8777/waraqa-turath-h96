# Contributing to `waraqa-turath-h96`

Thank you for helping improve open-source Classical Arabic (*Turath*) & Hadith OCR!

## Our Golden Rule for Heritage Ground Truth
- **Literal Ink Fidelity (`نقل المطبوع حرفياً`):** Ground-truth labels must match **what is physically printed in the scan**, including classical hadith abbreviations (`ثنا`, `نا`, `أنا`, `أبنا`, `ح`), archaic orthography (`إسحق`, `ثلثمائة`), and visible harakat — never auto-normalize to modern spelling.
- **Zero Train/Eval Leakage:** Never include images or pages from `benchmarks/` inside training datasets.
- **Preserve 8-Bit Grayscale:** Never apply harsh 1-bit Otsu/Sauvola thresholding in preprocessing pipelines; neural CTC at `H=96` relies on soft grayscale anti-aliasing to distinguish faint letterpress nuqat and hamzas.

## Ways to Contribute
1. **Report Hard Line Traps:** Open a GitHub Issue attaching the cropped line image (`.png`) + exact printed Arabic text + book/edition name.
2. **Layout & Reading Order (`framed_layout.py`):** Improve frame detection for complex multi-commentary layouts (e.g., *Matn* inside frame + *Sharh* + outer *Hashiyah*).
3. **Training & Distillation (`train/`):** Submit reproducible experiments improving Strict CER (with tashkeel) or Base CER on the blind benchmark suite.

All contributions are licensed under `Apache-2.0`.

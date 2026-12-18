"""Standalone command for line images, page images, and PDF books."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from . import __version__
from .reader import download_turath_model, DEFAULT_ONNX_FILE, FP32_ONNX_FILE

def _positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser(prog="waraqa-turath", description="Classical Arabic OCR with H96 and heritage scan cleanup.")
    p.add_argument("inputs", nargs="*", type=Path, help="PDFs or images")
    p.add_argument("-o", "--out", type=Path, help="output directory (default: INPUT-turath)")
    p.add_argument("--pages", help="PDF page range, e.g. 1-20,25")
    p.add_argument("--page", action="store_true", help="treat images as whole pages")
    p.add_argument("--title")
    p.add_argument("--model", type=Path, help="local reader ONNX override")
    p.add_argument("--model-dir", type=Path, help="local auxiliary ONNX files (flat or book/)")
    p.add_argument("--layout-model", type=Path)
    p.add_argument("--fp32", action="store_true", help="download/load FP32 instead of FP16")
    p.add_argument("--offline", action="store_true", help="use only local or cached models")
    p.add_argument("--download", action="store_true", help="download reader and book models, then exit")
    p.add_argument("--workers", type=_positive, default=1)
    p.add_argument("--threads", type=_positive, default=1, help="ONNX threads per worker")
    p.add_argument("--page-breaks", action="store_true")
    p.add_argument("--page-separator", help="template for TXT (empty disables)")
    p.add_argument("--no-english", action="store_true")
    p.add_argument("--no-clean", action="store_true", help="disable all grayscale cleanup")
    p.add_argument("--no-borders", action="store_true")
    p.add_argument("--no-illumination", action="store_true")
    p.add_argument("--no-despeckle", action="store_true")
    p.add_argument("--no-dewarp", action="store_true")
    p.add_argument("--no-framed-layout", action="store_true", help="disable frame-aware splitting and ordering")
    p.add_argument("--no-merge", action="store_true", help="disable framed collinear box merging")
    p.add_argument("--no-reorder", action="store_true", help="keep upstream reading order")
    p.add_argument("--no-crop", action="store_true", help="line images: do not crop margins")
    p.add_argument("--no-split", action="store_true", help="line images: do not split lines")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-V", "--version", action="version", version="%(prog)s " + __version__)
    return p


def _local(path):
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")
    return str(path.resolve())


def _reader(args):
    if args.model:
        return _local(args.model)
    name = FP32_ONNX_FILE if args.fp32 else DEFAULT_ONNX_FILE
    if args.model_dir:
        for candidate in (args.model_dir / name, args.model_dir / "models" / name):
            if candidate.is_file():
                return _local(candidate)
    return str(download_turath_model(fp32=args.fp32, offline=args.offline))


def _book_models(args, reader):
    from huggingface_hub import hf_hub_download
    from waraqa.book import ModelPaths
    from waraqa.ocr import HUB_REPO, AUX_HUB_REPO

    def auxiliary(name, optional=False):
        if args.model_dir:
            for rel in (Path("book") / name, Path(name)):
                file = args.model_dir / rel
                if file.is_file():
                    return _local(file)
        for repo in dict.fromkeys((HUB_REPO, AUX_HUB_REPO)):
            try:
                return hf_hub_download(repo, "book/" + name, local_files_only=args.offline)
            except Exception as exc:
                error = exc
        if optional:
            logging.warning("Optional model unavailable: %s", name)
            return None
        raise RuntimeError(f"Cannot resolve {name}: {error}") from error

    return ModelPaths(
        reader=reader, lines=auxiliary("lines.onnx"),
        layout=_local(args.layout_model) if args.layout_model else auxiliary("layout.onnx"),
        couplets=auxiliary("couplets.onnx"),
        english=None if args.no_english else auxiliary("english.onnx"),
        tables=auxiliary("tables.onnx", optional=True),
    )


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not args.inputs and not args.download:
        p.error("provide at least one input or --download")
    if args.download and args.inputs:
        p.error("--download does not accept inputs")
    if args.fp32 and args.model:
        p.error("--fp32 and --model cannot be combined")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    try:
        from waraqa.book.source import parse_page_range, IMAGE_SUFFIXES
        from .pipeline import PageOptions, convert_turath
        for path in args.inputs:
            if not path.is_file():
                p.error(f"input not found: {path}")
            if path.suffix.lower() not in IMAGE_SUFFIXES | {".pdf"}:
                p.error(f"unsupported input: {path}")
        pdf = any(path.suffix.lower() == ".pdf" for path in args.inputs)
        if args.pages and not pdf:
            p.error("--pages requires a PDF")
        pages = parse_page_range(args.pages) if args.pages is not None else None
        reader = _reader(args)
        if args.download:
            paths = _book_models(args, reader)
            print(paths)
            return 0
        if not (pdf or args.page):
            from waraqa import Waraqa
            model = Waraqa(reader, threads=args.threads)
            texts = model.read_many(args.inputs, crop=not args.no_crop, split=not args.no_split)
            for path, text in zip(args.inputs, texts):
                print(text if len(texts) == 1 else f"{path}\t{text}")
            return 0
        paths = _book_models(args, reader)
        options = PageOptions(
            borders=not (args.no_clean or args.no_borders),
            illumination=not (args.no_clean or args.no_illumination),
            despeckle=not (args.no_clean or args.no_despeckle),
            dewarp=not (args.no_clean or args.no_dewarp),
            framed_layout=not args.no_framed_layout, merge=not args.no_merge,
            reorder=not args.no_reorder, threads=args.threads,
        )
        first = args.inputs[0]
        out = args.out or first.with_name(first.stem + "-turath")
        kwargs = {} if args.page_separator is None else {"page_separator": args.page_separator}
        def progress(i, page):
            print(f"\rpage {i + 1}: {page.source_name or page.name}", file=sys.stderr, end="", flush=True)
        result = convert_turath(
            args.inputs, out, model_paths=paths, options=options, workers=args.workers,
            pages=pages, title=args.title, page_breaks=args.page_breaks,
            progress=progress, **kwargs,
        )
        print(file=sys.stderr)
        for output in (result.text, result.markdown, result.docx, result.epub, result.html, result.jsonl, result.searchable_pdf):
            if output is not None:
                print(output)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if args.verbose:
            logging.exception("OCR failed")
        else:
            print(f"waraqa-turath: {exc}", file=sys.stderr)
        return 1

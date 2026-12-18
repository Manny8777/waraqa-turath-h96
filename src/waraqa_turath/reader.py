"""
waraqa_turath.reader — Drop-in Hugging Face loader for `manny8777/waraqa-turath-h96`.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

HF_REPO_ID = "manny8777/waraqa-turath-h96"
GH_RELEASE_BASE = "https://github.com/Manny8777/waraqa-turath-h96/releases/download/v0.1.0"
DEFAULT_ONNX_FILE = "waraqa-turath-h96.onnx"
FP32_ONNX_FILE = "waraqa-turath-h96-fp32.onnx"
CHAR_LM6_FILE = "turath_char_lm6.pkl.gz"


def download_turath_model(fp32: bool = False, repo_id: str = HF_REPO_ID) -> Path:
    from huggingface_hub import hf_hub_download
    import urllib.request

    fname = FP32_ONNX_FILE if fp32 else DEFAULT_ONNX_FILE
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename=fname))
    except Exception:
        cache_dir = Path.home() / ".cache" / "waraqa-turath"
        cache_dir.mkdir(parents=True, exist_ok=True)
        dst = cache_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(f"{GH_RELEASE_BASE}/{fname}", dst)
        return dst


def load_turath_reader(
    onnx_path: Optional[str | Path] = None,
    *,
    fp32: bool = False,
    threads: Optional[int] = None,
):
    """Load `waraqa-turath-h96` as a drop-in `waraqa.Waraqa` line reader."""
    from waraqa import Waraqa

    resolved = Path(onnx_path) if onnx_path is not None else download_turath_model(fp32=fp32)
    kwargs = {"threads": threads} if threads is not None else {}
    return Waraqa(resolved, **kwargs)


def load_turath_book_models(
    onnx_path: Optional[str | Path] = None,
    *,
    fp32: bool = False,
    threads: int = 6,
    english: bool = True,
):
    """Load the full `waraqa.book` page-analysis pipeline with `waraqa-turath-h96` swapped in."""
    import waraqa.book as wb
    import waraqa.book.convert as conv

    resolved = Path(onnx_path) if onnx_path is not None else download_turath_model(fp32=fp32)
    paths = dataclasses.replace(wb.resolve_model_paths(version="v1", english=english), reader=str(resolved))
    return conv.load_models_from_paths(paths, threads=threads)

#!/usr/bin/env python3
"""
train_turath_v2.py
Flagship Quality-First Classical Arabic & Hadith Turath OCR Trainer:
  - High-Resolution Line Reader: H=80 (or 96), d=512, L=8, heads=8 (~29M params),
    100% drop-in compatible with Waraqa ONNX metadata (auto-reads line_height & max_width).
  - Identity-Preserving Warm-Start: bilinear vertical proj interpolation (64 -> 80/96) +
    Net2WiderNet width expansion (384 -> 512) + ReZero/identity depth expansion (6 -> 8 layers).
  - Multi-Era Balanced Sampling (Kutub al-Sittah + Human-Verified Freococo + Human-Reviewed Seemorg
    + Vintage 1893-1955 Mutoon) with Enhanced Turath Augmentations (tilt, 1-bit simulation, stroke
    thicken/thin, pores, gamma, SpecAugment).
  - Top-3 Checkpoint Averaging ("Model Soup") + automatic FP32 & FP16-weight ONNX export.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import pickle
import random
import re
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

WARAQA_REPO = Path(os.environ.get("WARAQA_REPO", "./waraqa"))
if str(WARAQA_REPO) not in sys.path:
    sys.path.insert(0, str(WARAQA_REPO))

from train.quantize import export_fp16_weights  # noqa: E402
from train.reader import (  # noqa: E402
    Reader,
    _widen_tensor,
    augment_real_ink,
    ctc_min_steps,
    evaluate_lines,
    save_checkpoint,
    save_safetensors,
    width_batches,
)
from waraqa.alphabet import DEFAULT_ALPHABET, normalize_label  # noqa: E402
from waraqa.bidi import paragraph_base, visual_label  # noqa: E402
from waraqa.ocr import PAD_RIGHT, preprocess  # noqa: E402

HARAKAT_STRIP_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u0618-\u061A\u08F0-\u08F2]")


def strip_harakat_keep_consonants(text: str) -> str:
    """Strip diacritics and tatweel while strictly preserving consonants, dots, hamzas, ta-marbuta, digits, and punctuation."""
    s = HARAKAT_STRIP_RE.sub("", text or "")
    return re.sub(r"\s+", " ", s).strip()


def build_visual_char_lm6(visual_lines: list[str], alphabet: list[str], out_path: Path, order: int = 6) -> None:
    """Build compact visual-order character 6-gram LM (.pkl.gz) matching WaraqaVisualCharLM."""
    counts: list[dict[str, dict[str, int]]] = [collections.defaultdict(lambda: collections.defaultdict(int)) for _ in range(order)]
    totals: list[dict[str, int]] = [collections.defaultdict(int) for _ in range(order)]
    for vis in visual_lines:
        if not vis:
            continue
        padded = "^" * (order - 1) + vis
        for idx in range(order - 1, len(padded)):
            ch = padded[idx]
            counts[0][""][ch] += 1
            totals[0][""] += 1
            for k in range(1, order):
                ctx = padded[idx - k : idx]
                counts[k][ctx][ch] += 1
                totals[k][ctx] += 1
    pruned_counts: list[dict[str, dict[str, int]]] = []
    pruned_totals: list[dict[str, int]] = []
    for k in range(order):
        min_tot = 1 if k <= 2 else (2 if k <= 4 else 3)
        ck: dict[str, dict[str, int]] = {}
        tk: dict[str, int] = {}
        for ctx, tot in totals[k].items():
            if tot >= min_tot:
                ck[ctx] = dict(counts[k][ctx])
                tk[ctx] = int(tot)
        pruned_counts.append(ck)
        pruned_totals.append(tk)
    payload = {
        "order": order,
        "log_backoff": math.log(0.4),
        "vocab_size": len(alphabet),
        "counts": pruned_counts,
        "totals": pruned_totals,
    }
    with gzip.open(out_path, "wb", compresslevel=6) as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  [CharLM-{order}] Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) from {len(visual_lines):,} lines", flush=True)


def load_warm_start_xl(
    base_path: Path,
    alphabet: list[str],
    line_height: int,
    d: int,
    layers: int,
    heads: int,
    time_mask_prob: float,
) -> tuple[Reader, dict[str, int]]:
    """Warm-start a wider, taller, and deeper Reader with identity-preserving extra Transformer layers."""
    model = Reader(
        n_classes=len(alphabet) + 1,
        d=d,
        layers=layers,
        heads=heads,
        line_height=line_height,
        time_mask_prob=time_mask_prob,
    )
    with safe_open(str(base_path), "pt") as f:
        meta = f.metadata()
    src_alphabet: list[str] = json.loads(meta["alphabet"])
    src_state = load_file(str(base_path))
    dst_state = model.state_dict()
    stats = {"exact": 0, "widened": 0, "proj_interp": 0, "new_depth_layers": 0, "head_exact": 0}

    # First identify extra Transformer encoder layers beyond source depth -> identity-preserving init!
    src_enc_layers = {
        int(k.split(".")[2]) for k in src_state if k.startswith("enc.layers.") and k.split(".")[2].isdigit()
    }
    max_src_layer = max(src_enc_layers) if src_enc_layers else -1

    for name, dst_t in list(dst_state.items()):
        if name.startswith("head."):
            continue
        if name.startswith("enc.layers."):
            li = int(name.split(".")[2])
            if li > max_src_layer:
                t = dst_t.clone()
                if name.endswith(("out_proj.weight", "linear2.weight")):
                    t.mul_(1e-3)
                elif name.endswith(".bias"):
                    t.zero_()
                elif "norm" in name and name.endswith(".weight"):
                    t.fill_(1.0)
                dst_state[name] = t
                if name.endswith("norm1.weight"):
                    stats["new_depth_layers"] += 1
                continue

        if name not in src_state:
            continue
        src_t = src_state[name]
        if src_t.shape == dst_t.shape:
            dst_state[name] = src_t.clone()
            stats["exact"] += 1
        elif name == "proj.weight":
            d_src, in_src = src_t.shape
            d_dst, in_dst = dst_t.shape
            h_src, h_dst = in_src // 128, in_dst // 128
            if h_src != h_dst:
                w3 = src_t.view(d_src, 128, h_src)
                w_interp = F.interpolate(w3, size=h_dst, mode="linear", align_corners=True) * (h_src / h_dst)
                src_proj = w_interp.reshape(d_src, in_dst).contiguous()
            else:
                src_proj = src_t
            w_out = dst_t.clone() * 0.05
            w_out[:d_src, :] = src_proj
            dst_state[name] = w_out
            stats["proj_interp"] = 1
        else:
            wid = _widen_tensor(src_t, dst_t, name)
            if wid is not None:
                dst_state[name] = wid
                stats["widened"] += 1

    # Transfer CTC head cleanly
    src_w, src_b = src_state["head.weight"], src_state["head.bias"]
    dst_w, dst_b = dst_state["head.weight"].clone(), dst_state["head.bias"].clone()
    src_idx = {ch: i + 1 for i, ch in enumerate(src_alphabet)}
    sd = src_w.shape[1]
    nn.init.xavier_uniform_(dst_w[1:])
    dst_w[:, sd:].zero_()
    dst_w[0, :sd] = src_w[0]
    dst_b[0] = src_b[0]
    dst_b[1:].fill_(-2.0)
    for dst_i, ch in enumerate(alphabet, start=1):
        if ch in src_idx:
            si = src_idx[ch]
            dst_w[dst_i, :sd] = src_w[si]
            dst_b[dst_i] = src_b[si]
            stats["head_exact"] += 1
    dst_state["head.weight"] = dst_w
    dst_state["head.bias"] = dst_b
    model.load_state_dict(dst_state)
    return model, stats


def augment_turath_ink(
    ink: np.ndarray,
    min_ctc_steps: int,
    rng: random.Random,
    max_width: int,
) -> np.ndarray:
    """Waraqa real-ink augs + classical print-house extras (tilt, ink bleed, faint type, 1-bit scan)."""
    out = augment_real_ink(ink, min_ctc_steps, rng, max_width=max_width)
    h, w = out.shape

    # 1. Vintage print-house thick letterpress ink bleed (Bulaq / Misriyya / Shakir stacked harakat touching dots)
    r_bleed = rng.random()
    if r_bleed < 0.20:
        k = np.ones((2, 2), np.uint8)
        dil = cv2.dilate(out, k, iterations=1)
        alpha = rng.uniform(0.25, 0.55)
        out = (1.0 - alpha) * out + alpha * dil
    elif r_bleed < 0.34:
        # Worn / faint 1930s-1950s metal type stroke thinning
        k = np.ones((2, 2), np.uint8)
        ero = cv2.erode(out, k, iterations=1)
        alpha = rng.uniform(0.20, 0.45)
        out = (1.0 - alpha) * out + alpha * ero

    # 2. Occasional mild residual line tilt (+/- 1.2 deg)
    if rng.random() < 0.22 and w >= 64:
        ang = rng.uniform(-1.2, 1.2)
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # 3. Occasional 1-bit hard monochrome scan simulation (teaches crisp JBIG2/CCITT robustness)
    if rng.random() < 0.16:
        thr = rng.uniform(0.32, 0.52)
        sharpness = rng.uniform(12.0, 26.0)
        out = 1.0 / (1.0 + np.exp(-sharpness * (out - thr)))

    # 4. Top-edge neighbor-line descender/kasrah "bite" immunity (DBNet crop edge tolerance)
    if rng.random() < 0.14 and w >= 80 and h >= 64:
        bite_h = rng.randint(2, 5)
        for _ in range(rng.randint(2, 6)):
            mx = rng.randint(10, w - 18)
            mw = rng.randint(4, 14)
            mark_ink = rng.uniform(0.35, 0.85)
            out[0:bite_h, mx : min(w, mx + mw)] = np.maximum(out[0:bite_h, mx : min(w, mx + mw)], mark_ink)

    return out.astype(np.float32, copy=False)


def collate_turath(
    samples: list[tuple[np.ndarray, list[int], str]],
    line_height: int,
    augment_rng: random.Random | None,
    max_width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    imgs = [
        augment_turath_ink(img, ctc_min_steps(ids), augment_rng, max_width=max_width)
        if augment_rng is not None
        else (img.astype(np.float32) * (1.0 / 255.0) if img.dtype == np.uint8 else img)
        for img, ids, _ in samples
    ]
    width = -(-(max(im.shape[1] for im in imgs) + PAD_RIGHT) // 4) * 4
    x = np.zeros((len(samples), 1, line_height, width), np.float32)
    for r, im in enumerate(imgs):
        x[r, 0, :, : im.shape[1]] = im
    widths = torch.tensor([im.shape[1] for im in imgs], dtype=torch.long)
    targets = torch.tensor([c for s in samples for c in s[1]], dtype=torch.long)
    target_lengths = torch.tensor([len(s[1]) for s in samples], dtype=torch.long)
    return torch.from_numpy(x), widths, targets, target_lengths


def load_folder(
    folder: Path,
    alphabet: list[str],
    line_height: int,
    max_width: int,
    max_samples: int = 0,
    strip_harakat: bool = False,
) -> tuple[list[tuple[np.ndarray, list[int], str]], list[str]]:
    index = {ch: i + 1 for i, ch in enumerate(alphabet)}
    tsv = folder / "labels.tsv"
    if not tsv.exists():
        print(f"  [SKIP missing] {tsv}", flush=True)
        return [], []
    rows = [r for r in tsv.read_text(encoding="utf-8").splitlines() if r.strip() and "\t" in r]
    if max_samples > 0 and len(rows) > max_samples:
        idxs = np.linspace(0, len(rows) - 1, max_samples, dtype=int)
        rows = [rows[i] for i in idxs]
    lines: list[tuple[np.ndarray, list[int], str]] = []
    names: list[str] = []
    for ri, row in enumerate(rows, 1):
        name, text = row.split("\t", 1)
        if strip_harakat:
            text = strip_harakat_keep_consonants(text)
        norm = normalize_label(text)
        if strip_harakat:
            norm = strip_harakat_keep_consonants(norm)
        if not norm:
            continue
        vis = visual_label(norm, base=paragraph_base(norm))
        if any(ch not in index for ch in vis):
            continue
        p = folder / name
        if not p.exists():
            continue
        image = preprocess(p, crop=False, line_height=line_height, max_width=max_width)
        target_ids = [index[ch] for ch in vis]
        if (image.shape[1] + 3) // 4 < ctc_min_steps(target_ids):
            continue
        ink_u8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
        lines.append((ink_u8, target_ids, norm))
        names.append(name)
        if ri % 25000 == 0:
            print(f"    loaded {ri:,}/{len(rows):,} from {folder}...", flush=True)
    print(f"  [data] {folder}: kept={len(lines):,} (H={line_height}, crop=False)", flush=True)
    return lines, names


def average_state_dicts(states: list[dict[str, torch.Tensor]], bn_donor: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Model Soup: uniform average of floating-point weights across top-K checkpoints, preserving BN stats."""
    out: dict[str, torch.Tensor] = {}
    n = float(len(states))
    for k, v in bn_donor.items():
        if "running_" in k or "num_batches_tracked" in k or not v.is_floating_point():
            out[k] = v.clone()
        else:
            acc = torch.zeros_like(v, dtype=torch.float32)
            for st in states:
                acc.add_(st[k].float())
            out[k] = (acc / n).to(v.dtype)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--sources", nargs="+", required=True, help="folder[:repeat_weight[:max_samples]]")
    ap.add_argument("--val-dir", type=Path, default=Path(r"./data\dataset\val"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", default="v2-turath-xl")
    ap.add_argument("--line-height", type=int, default=80)
    ap.add_argument("--max-width", type=int, default=2560)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--max-pixels", type=int, default=28 * 1024)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--time-mask-prob", type=float, default=0.22)
    ap.add_argument("--resume-weights", type=Path, default=None, help="Load exact matching state_dict directly (Stage 2b polish)")
    ap.add_argument("--strip-harakat", action="store_true", help="Train harakat-free consonant/dot specialist model + base CharLM6")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    alphabet = list(DEFAULT_ALPHABET)

    if args.resume_weights is not None:
        model = Reader(
            n_classes=len(alphabet) + 1,
            d=args.d,
            layers=args.layers,
            heads=args.heads,
            line_height=args.line_height,
            time_mask_prob=args.time_mask_prob,
        )
        st = load_file(str(args.resume_weights))
        if args.strip_harakat and "head.bias" in st:
            hb = st["head.bias"].clone()
            for idx_ch, ch in enumerate(alphabet, start=1):
                if HARAKAT_STRIP_RE.match(ch):
                    hb[idx_ch] = -12.0
            st["head.bias"] = hb
        model.load_state_dict(st)
        wstats = {"resumed_exact": str(args.resume_weights.name), "strip_harakat": bool(args.strip_harakat)}
    else:
        model, wstats = load_warm_start_xl(
            args.base, alphabet, args.line_height, args.d, args.layers, args.heads, args.time_mask_prob
        )
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"MODEL: {n_params:.2f}M params (H={args.line_height}, Wmax={args.max_width}, d={args.d}, L={args.layers}, heads={args.heads}) "
        f"on {device} | warm_start={wstats}",
        flush=True,
    )

    train_pool: list[tuple[np.ndarray, list[int], str]] = []
    unique_visual_for_lm: list[str] = []
    unique_total = 0
    for spec in args.sources:
        parts = spec.split("|")
        folder = Path(parts[0])
        weight = int(parts[1]) if len(parts) > 1 else 1
        max_s = int(parts[2]) if len(parts) > 2 else 0
        lines, _ = load_folder(folder, alphabet, args.line_height, args.max_width, max_samples=max_s, strip_harakat=args.strip_harakat)
        unique_total += len(lines)
        for _, _, norm_txt in lines:
            unique_visual_for_lm.append(visual_label(norm_txt, base=paragraph_base(norm_txt)))
        for _ in range(weight):
            train_pool.extend(lines)

    val_lines, val_names = load_folder(args.val_dir, alphabet, args.line_height, args.max_width, strip_harakat=args.strip_harakat)
    val_by_ed: dict[str, list[tuple[np.ndarray, list[int], str]]] = {}
    for sample, fn in zip(val_lines, val_names):
        ed = Path(fn).name.split("_")[0]
        val_by_ed.setdefault(ed, []).append(sample)

    print(f"TRAIN POOL: unique={unique_total:,} -> weighted={len(train_pool):,} | val={len(val_lines):,}", flush=True)

    def log_eval(tag: str) -> dict[str, float]:
        m = evaluate_lines(model, val_lines, alphabet, args.line_height, device, args.max_pixels)
        parts = []
        for ed in sorted(val_by_ed):
            em = evaluate_lines(model, val_by_ed[ed], alphabet, args.line_height, device, args.max_pixels)
            parts.append(f"{ed}:{100*em['cer_strict']:.2f}/{100*em['cer_base']:.2f}")
        print(
            f"  [{tag:10s}] ALL: strict={100*m['cer_strict']:.2f}% | no_tash={100*m['cer_no_tashkeel']:.2f}% | "
            f"base={100*m['cer_base']:.2f}% || " + " ".join(parts),
            flush=True,
        )
        return m

    def score_metrics(m: dict[str, float]) -> float:
        if args.strip_harakat:
            return 0.75 * m["cer_base"] + 0.25 * m["cer_no_tashkeel"]
        return 0.65 * m["cer_base"] + 0.25 * m["cer_no_tashkeel"] + 0.10 * m["cer_strict"]

    before = log_eval("before")
    before_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_score = float("inf")
    top_ckpts: list[tuple[float, dict[str, torch.Tensor]]] = []
    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015)
    batches_per_epoch = max(1, len(width_batches(train_pool, args.max_pixels, shuffle=False)))
    total_steps = max(1, (batches_per_epoch // args.grad_accum) * args.epochs)
    print(f"Schedule: {args.epochs} epochs x {batches_per_epoch} microbatches ({total_steps} opt steps), lr={args.lr:.1e}", flush=True)

    def set_lr(step: int) -> float:
        if step < args.warmup_steps:
            scale = (step + 1) / max(1, args.warmup_steps)
        else:
            progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
            scale = 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        lr = args.lr * scale
        for g in optimizer.param_groups:
            g["lr"] = lr
        return lr

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))
    print(f"AMP mode: dtype={amp_dtype} | scaler={scaler.is_enabled()}", flush=True)
    aug_rng = random.Random(args.seed + 77773)
    global_step = 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = args.out_dir / f"{args.name}-fp32.onnx"
    fp16_onnx = args.out_dir / f"{args.name}.onnx"
    history = [{"epoch": 0, "before": before}]

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        groups = width_batches(train_pool, args.max_pixels, shuffle=True)
        tot_loss = 0.0
        n_micro = n_lines = 0
        optimizer.zero_grad()

        for micro, ids in enumerate(groups):
            x, widths, targets, target_lengths = collate_turath(
                [train_pool[i] for i in ids], args.line_height, aug_rng, args.max_width
            )
            n_lines += x.shape[0]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                logprobs, lengths = model(x.to(device, non_blocking=True), widths.to(device, non_blocking=True))
            loss = F.ctc_loss(
                logprobs.transpose(0, 1).float().cpu(),
                targets,
                lengths.cpu(),
                target_lengths,
                blank=0,
                zero_infinity=True,
            )
            if torch.isfinite(loss):
                scaler.scale(loss / args.grad_accum).backward()
                tot_loss += float(loss.item())
                n_micro += 1

            if (micro + 1) % args.grad_accum == 0 or micro == len(groups) - 1:
                set_lr(global_step)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                global_step += 1
                d = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                        else:
                            ema_state[k].copy_(v)

        dt = time.time() - t0
        print(
            f"epoch {epoch:02d}/{args.epochs} ({dt:.1f}s, {n_lines:,} lines, lr={optimizer.param_groups[0]['lr']:.2e}): "
            f"loss={tot_loss / max(n_micro, 1):.4f}",
            flush=True,
        )

        live_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema_eval = {
            k: (live_backup[k] if ("running_" in k or "num_batches_tracked" in k) else ema_state[k].to(live_backup[k].dtype))
            for k in live_backup
        }

        m_live = log_eval(f"ep{epoch:02d}")
        s_live = score_metrics(m_live)

        model.load_state_dict(ema_eval)
        m_ema = log_eval(f"ep{epoch:02d}_ema")
        s_ema = score_metrics(m_ema)
        model.load_state_dict(live_backup)

        if s_ema <= s_live:
            cand_sc, cand_st, picked = s_ema, {k: v.detach().cpu().clone() for k, v in ema_eval.items()}, "ema"
        else:
            cand_sc, cand_st, picked = s_live, {k: v.detach().cpu().clone() for k, v in live_backup.items()}, "live"

        history.append({"epoch": epoch, "loss": tot_loss / max(n_micro, 1), "live": m_live, "ema": m_ema, "picked": picked})

        # Maintain top-3 checkpoints for Model Soup!
        top_ckpts.append((cand_sc, cand_st))
        top_ckpts.sort(key=lambda item: item[0])
        top_ckpts = top_ckpts[:3]

        if cand_sc < best_score:
            best_score = cand_sc
            model.load_state_dict(cand_st)
            save_safetensors(model, alphabet, args.line_height, args.max_width, fp32_onnx, args.name)
            model.to(device)
            model.load_state_dict(live_backup)
            model.train()
            print(f"  *** NEW BEST ({picked}) score={best_score:.5f} saved safetensors ***", flush=True)

    # Evaluate Top-K Trained + Anchor v3 Model Soup vs Single Best!
    best_single_sc, best_single_st = top_ckpts[0]
    final_state = best_single_st
    soup_candidates = [st for _, st in top_ckpts[:2]] + [before_state]
    soup_st = average_state_dicts(soup_candidates, best_single_st)
    model.load_state_dict(soup_st)
    model.to(device)
    m_soup = log_eval("model_soup")
    s_soup = score_metrics(m_soup)
    history.append({"model_soup": m_soup, "soup_score": s_soup, "best_single_score": best_single_sc, "before_score": score_metrics(before)})
    if s_soup <= best_single_sc + 0.00015:
        print(f"  *** MODEL SOUP SELECTED ({s_soup:.5f} vs single {best_single_sc:.5f}, before {score_metrics(before):.5f})! Exporting Model Soup! ***", flush=True)
        final_state = soup_st
    else:
        print(f"  [Model Soup] Single best ({best_single_sc:.5f}) beat soup ({s_soup:.5f}); exporting single best.", flush=True)

    model.load_state_dict(final_state)
    save_checkpoint(model, alphabet, args.line_height, args.max_width, fp32_onnx, args.name)
    export_fp16_weights(fp32_onnx, fp16_onnx, version=args.name)
    if unique_visual_for_lm:
        lm_name = "turath_base_lm6.pkl.gz" if args.strip_harakat else "turath_char_lm6.pkl.gz"
        build_visual_char_lm6(unique_visual_for_lm, alphabet, args.out_dir / lm_name, order=6)
    (args.out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"EXPORTED: {fp32_onnx} ({fp32_onnx.stat().st_size/1e6:.2f} MB) & "
        f"{fp16_onnx} ({fp16_onnx.stat().st_size/1e6:.2f} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

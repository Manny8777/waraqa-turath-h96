from importlib import import_module
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from waraqa_turath.cli import main
from waraqa_turath.pipeline import PageOptions, _analysis_hooks, _original_box
from waraqa_turath.page_clean import dewarp_curved_baselines
from waraqa_turath.framed_layout import PageFrame, split_boxes_at_frame, reorder_framed_page


def test_help(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    assert "--no-dewarp" in capsys.readouterr().out


def test_invalid_workers():
    with pytest.raises(SystemExit) as e:
        main(["--workers", "0", "book.pdf"])
    assert e.value.code == 2


def test_book_switches(tmp_path, monkeypatch):
    import waraqa_turath.cli as cli
    import waraqa_turath.pipeline as pipe
    from types import SimpleNamespace

    pdf = tmp_path / "book.pdf"
    pdf.touch()
    monkeypatch.setattr(cli, "_reader", lambda args: "reader")
    monkeypatch.setattr(cli, "_book_models", lambda args, reader: "model_paths")
    seen = {}
    def fake(inputs, out, **kw):
        seen.update(kw)
        seen["out"] = out
        return SimpleNamespace(**dict.fromkeys(("text", "markdown", "docx", "epub", "html", "jsonl", "searchable_pdf")))
    monkeypatch.setattr(pipe, "convert_turath", fake)
    assert main([str(pdf), "--workers", "2", "--threads", "3", "--pages", "2-4", "--no-dewarp", "--no-despeckle", "--no-reorder", "--page-breaks"]) == 0
    assert seen["workers"] == 2
    assert seen["pages"] == [2, 3, 4]
    assert seen["options"] == PageOptions(dewarp=False, despeckle=False, reorder=False, threads=3)
    assert seen["page_breaks"]
    assert seen["out"] == tmp_path / "book-turath"


def test_hooks_restored():
    conv = import_module("waraqa.book.convert")
    old = conv.analyze_page, conv._worker_init
    with pytest.raises(RuntimeError):
        with _analysis_hooks(PageOptions()):
            assert conv.analyze_page is not old[0]
            raise RuntimeError()
    assert (conv.analyze_page, conv._worker_init) == old


def test_source_geometry_and_blank_dewarp():
    gray = np.full((400, 400), 240, np.uint8)
    offsets = np.full(400, 99.0, dtype=np.float32)
    result, bow = dewarp_curved_baselines(gray, column_offsets=offsets)
    assert bow == 0 and not offsets.any()
    assert np.array_equal(result, gray)
    offsets[10:20] = np.linspace(-2, 3, 10)
    assert _original_box((10, 10, 20, 20), offsets, 400) == (10, 8, 20, 23)


def test_frame_split_and_roles():
    from waraqa.book.page import Page, Line, Role
    frame = PageFrame(100, 110, 390, 400, 30, 40, 450, 460, 500, 500)
    assert split_boxes_at_frame([(50, 100, 450, 120)], frame) == [(50, 100, 100, 120), (110, 100, 390, 120), (400, 100, 450, 120)]
    lines = [Line((410, 100, 480, 120), "حاشية", ""), Line((120, 100, 380, 120), "متن", "")]
    page = Page("p", 500, 500, lines, [0, 1], [], [])
    reorder_framed_page(page, frame)
    assert page.order == [1, 0]
    assert page.lines[0].role == Role.MARGINALIA


def test_pre_recognition_split_and_source_mapping(monkeypatch):
    from types import SimpleNamespace
    from waraqa.book import analyze as wa
    from waraqa.book.page import Page, Line, Role
    import waraqa_turath.pipeline as pipe
    frame = PageFrame(100, 110, 390, 400, 30, 40, 450, 460, 500, 500)
    original = Image.new("RGB", (500, 500), "white")
    boxes = [(50, 100, 450, 120)]
    seen = {}
    monkeypatch.setattr(wa, "_auto_orient", lambda models, gray: (gray, boxes, 0))
    monkeypatch.setattr(pipe, "detect_page_frame", lambda gray: frame)
    def fake_dewarp(gray, *, column_offsets):
        column_offsets[:] = 5
        return gray, 5
    monkeypatch.setattr(pipe, "dewarp_curved_baselines", fake_dewarp)
    def fake_detect(models, gray, boxes):
        seen["boxes"] = boxes
        return boxes
    monkeypatch.setattr(wa, "detect", fake_detect)
    def fake_build(name, gray, det, *args):
        lines = [Line(b, "text", "") for b in det]
        return wa.AnalyzedPage(Page(name, 500, 500, lines, list(range(len(lines))), [], []), {})
    monkeypatch.setattr(wa, "build_page", fake_build)
    models = SimpleNamespace(lines=SimpleNamespace(detect=lambda pixels: boxes), couplets=None, tables=None)
    result = pipe.analyze_turath_page(models, "p", original, options=PageOptions(merge=False))
    assert seen["boxes"] == [(50, 100, 100, 120), (110, 100, 390, 120), (400, 100, 450, 120)]
    assert result.page.lines[1].box == (110, 105, 390, 125)
    assert result.page.order == [1, 2, 0]
    assert result.page.lines[0].role == Role.MARGINALIA

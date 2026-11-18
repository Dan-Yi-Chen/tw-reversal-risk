"""報告圖(notebooks/danny/make_report_figures.py)的數字要跟文件對得上。

- NUMBERS 裡註明了文件(doc)的數字，要出現在那份文件裡：圖跟原始文件對得上。
- 文件沒寫、由程式算的數字(run)，要出現在 docs/REPORT_KIT.md：圖跟報告素材對得上。
- 有裝 matplotlib、也有中文字型的話，實際畫一次全部的圖(中英文)。

換了資料包、文件的數字更新之後這裡會失敗 —— 提醒圖要跟著重畫。
檢查的是「這串數字有沒有出現在文件裡」，擋得住「改了一邊忘了另一邊」，擋不住抄錯格子；抄的時候還是要對表。
"""
from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks" / "danny"))

import make_report_figures as mrf  # noqa: E402

SKIP_KEYS = {"doc", "run", "years", "names_en"}


def _flatten(v):
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from _flatten(x)
    else:
        yield v


def _written(key, field, v):
    """這個數字在文件裡會怎麼寫。"""
    if isinstance(v, str):
        return v
    if field in ("n", "events_20d") or field.endswith("_n"):          # 事件數:千分位、整數
        return f"{v:,}"
    if field.endswith("_pct"):
        return f"{v:.1f}%"
    if field.endswith("_pp"):                                          # 百分點:帶正負號、一位小數
        return f"{v:+.1f}"
    if key.startswith("gain_"):
        return f"{v:+.3f}"
    if key == "kr_kang":
        return f"{v:.4f}"
    return f"{v:.3f}"


def _text(rel):
    return (REPO / rel).read_text(encoding="utf-8").replace("−", "-")     # 文件的負號用數學減號 U+2212


def _docs(d):
    doc = d.get("doc", "docs/REPORT_KIT.md")
    return [doc] if isinstance(doc, str) else list(doc)


def _missing():
    bad = []
    for key, d in mrf.NUMBERS.items():
        target = " 或 ".join(_docs(d))
        text = "\n".join(_text(rel) for rel in _docs(d))
        for field, values in d.items():
            if field in SKIP_KEYS:
                continue
            for v in _flatten(values):
                s = _written(key, field, v)
                if s not in text:
                    bad.append(f"{key}.{field} = {s}(應該出現在 {target})")
    return bad


def test_every_number_has_a_source():
    for key, d in mrf.NUMBERS.items():
        assert ("doc" in d) != ("run" in d), f"{key}:要註明 doc(哪份文件)或 run(哪支程式)其中一個"
        for rel in _docs(d):
            assert (REPO / rel).exists(), f"{key}:{rel} 不存在"


def test_numbers_match_the_docs():
    bad = _missing()
    assert not bad, "圖上的數字在文件裡找不到(文件更新了的話，改 NUMBERS 再重畫):\n  " + "\n  ".join(bad)


def test_checker_catches_a_changed_number(monkeypatch):
    """檢查本身要會抓到錯:隨便改一個數字，_missing 要報出來。"""
    changed = {k: dict(v) for k, v in mrf.NUMBERS.items()}
    changed["test_auroc"]["model"] = [0.525, 0.585, 0.572, 0.999]
    monkeypatch.setattr(mrf, "NUMBERS", changed)
    assert any("0.999" in b for b in _missing())


def test_figures_render(tmp_path):
    pytest.importorskip("matplotlib")
    if not mrf.available_fonts(mrf.ZH_FONTS):
        pytest.skip("這台電腦沒有中文字型")
    mrf.main(["--out", str(tmp_path)])
    import matplotlib.image as mpimg
    for lang in ("zh", "en"):
        files = sorted((tmp_path / lang).glob("*.png"))
        assert [f.stem for f in files] == [name for name, _ in mrf.FIGURES]
        for f in files:
            h, w = mpimg.imread(f).shape[:2]
            assert (w, h) == (2000, 1125), f"{lang}/{f.name} 不是 16:9 的 2000×1125:{w}×{h}"
    assert (tmp_path / "overview.png").exists()

"""文件教的 import 必須真的能用。

真實案例:`load_margin` 寫進了 load.py,但沒加進 twdata/__init__.py 的匯出,
而 GETTING_STARTED、CONTRIBUTING、notebooks/README 三份文件都教組員
`from twdata import load_prices, load_universe, load_margin` ——
照文件做的人第一行就 ImportError,而且這種錯本機的人永遠不會發現(自己不會照文件打)。

這個測試把所有文件裡的 `from twdata import ...` 都挖出來逐一匯入。
"""
from __future__ import annotations

import importlib
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
# 名字清單只抓同一行:用 `[\w ,]` 而不是 `[\w\s,]` —— `\s` 會吃換行,
# 會把下一行開頭的變數名(例如 `px`)也當成要匯入的名字。
_IMPORT_RE = re.compile(r"from[ \t]+(twdata|twrisk)(\.[\w.]+)?[ \t]+import[ \t]+([\w ,]+)")


def _doc_imports():
    found = []
    for p in list(REPO.glob("*.md")) + list((REPO / "docs").glob("*.md")) + list((REPO / "notebooks").rglob("*.md")):
        for m in _IMPORT_RE.finditer(p.read_text(encoding="utf-8")):
            module = m.group(1) + (m.group(2) or "")
            for name in (n.strip() for n in m.group(3).split(",")):
                if name:
                    found.append((p.relative_to(REPO).as_posix(), module, name))
    return found


def test_docs_contain_imports():
    assert _doc_imports(), "文件裡應該至少有一個 from twdata import 範例"


def test_every_documented_import_works():
    bad = []
    for doc, module, name in _doc_imports():
        mod = importlib.import_module(module)
        if not hasattr(mod, name):
            bad.append(f"{doc}: from {module} import {name}")
    assert not bad, "文件教的 import 在程式裡不存在:\n  " + "\n  ".join(bad)

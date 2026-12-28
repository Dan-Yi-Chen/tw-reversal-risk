"""Report 6.9: scores and outcomes of the three hand-picked 2026 examples.

The report used XGBoost 3.4.1 on two threads for these cases, so run this check with that version. Another number
of threads moves these scores by up to 0.04, and another version can move a single score by more.

Run: python -B notebooks/report_checks/three_cases.py
"""
from common import compare, scored, xgboost

t = scored()
t = t[t.year == 2026].assign(share_below=lambda g: g.score.rank(pct=True))
assert xgboost.__version__ == "3.4.1", "the report used XGBoost 3.4.1 for these cases"
rows = []
for code, day, score, outcome, hit in (("6770", "2026-06-25", .61, "fell_first", 4), ("2912", "2026-06-05", .51, "neither", None), ("2454", "2026-04-23", .34, "rose_first", 3)):
    r = t[(t.code == code) & (t.date == day)].iloc[0]
    assert r.outcome.startswith(outcome) and (hit is None or int(r.hit_day) == hit)
    print(code, day, r.outcome, "first barrier on day", r.hit_day, "| share of 2026 events with a lower score", round(r.share_below, 2))
    rows.append(("Table 6.9", f"{code} score", score, r.score, 2))
    if hit is None:
        rows.append(("Table 6.9", f"{code} return on day 20 %", 3.4, 100 * r.end_return_20d, 1))
compare(rows, "three_cases_check.csv")

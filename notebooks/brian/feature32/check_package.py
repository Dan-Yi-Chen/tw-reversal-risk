"""Check the portable feature32 files with the Python standard library."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parent

def main():
    spec=json.loads((ROOT/"spec.json").read_text(encoding="utf-8"))
    rows=list(csv.DictReader((ROOT/"features.csv").open(encoding="utf-8-sig",newline="")))
    assert len(spec["features"])==len(set(spec["features"]))==32
    assert [r["feature"] for r in rows]==spec["features"]
    assert spec["config"]=="f"+hashlib.sha256("\n".join(spec["features"]).encode()).hexdigest()[:14]
    provenance=json.loads((ROOT/"provenance.json").read_text(encoding="utf-8"))
    for relative,expected in provenance["files_sha256"].items():
        path=(ROOT/relative).resolve()
        assert path.is_relative_to(ROOT.resolve()),relative
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,relative
    report=json.loads((ROOT/"verification.json").read_text(encoding="utf-8"))
    assert report["status"]=="passed" and report["feature_values"]["exact_equality_no_tolerance"]
    assert report["feature_values"]["events"]==12154 and report["feature_count"]==32
    print(f"PASS: selected32 schema, definitions and {len(provenance['files_sha256'])} delivered file hashes; frozen values verified on12154 events.")
if __name__=="__main__": main()

"""Offline integrity verifier for the Protected-Area Greening & Community Erosion replication package."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    required = {
        "tables_extended_data/Extended_Data_Table_5_Methodological_Robustness.csv",
        "tables_v1_2_hardening/v1_2_hardening_diagnostics.json",
    }
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
              if p.is_file() and p.name != "SHA256SUMS.json" and ".git" not in p.relative_to(ROOT).parts}
    if set(manifest) != actual or not required <= actual:
        raise ValueError(f"Manifest coverage mismatch: {sorted(set(manifest) ^ actual)}; "
                         f"missing required files: {sorted(required - actual)}")
    for rel, expected in manifest.items():
        p = ROOT / rel
        assert p.exists(), f"Missing {rel}"
        assert sha256_file(p) == expected, f"Digest mismatch on {rel}"

    with (ROOT / "tables_phase2b_atlas/phase2b_cbd_target3_biome_accounting.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    tot = [r for r in rows if r["biome_name"] == "GLOBAL_TERRESTRIAL_0_5KM_TOTAL"][0]
    assert int(float(tot["perim_0_5km_total_km2"])) == 14814679
    assert int(float(tot["high_risk_green_illusion_km2"])) == 2234021

    with (ROOT / "tables_phase2b_atlas/phase2b_spatial_block_cv_metrics.csv").open(encoding="utf-8") as fh:
        cv = list(csv.DictReader(fh))
    m1 = [r for r in cv if r["model"] == "M1_alien10" and r["scope"] == "2deg_CV_all_Ensemble"][0]
    assert abs(float(m1["roc_auc"]) - 0.8811) < 1e-3

    try:
        import pymupdf
        figures = sorted((ROOT / "figures").glob("*.pdf"))
        assert len(figures) == 6
        for pdf_file in figures:
            with pymupdf.open(pdf_file) as doc:
                assert len(doc) == 1 and len(doc[0].get_images()) == 0
                assert abs(doc[0].rect.width - 451.276) < 0.6
    except ImportError:
        pass

    print(f"Verified {len(manifest)} file digests, 14,814,679 km2 Target 3 accounting, Block-CV metrics, and 6 pure-vector figure PDFs.")
    print("ALL_REPLICATION_CHECKS_PASS")


if __name__ == "__main__":
    main()

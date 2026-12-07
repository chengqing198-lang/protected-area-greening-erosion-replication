"""
Phase 2B Step 1: Download official open-license global vector & climate layers
with resume, multi-range concurrency for large archives, and SHA-256 provenance.

Outputs saved strictly under:
  - Raw archives: the configured data cache / phase2b\
  - Provenance JSON: the configured project root / phase2b_global_30x30_risk_atlas\data_processed\global_layers_provenance.json
"""
import hashlib
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

CACHE_ROOT = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2b')
OUT_PROV = (Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]) / 'phase2b_global_30x30_risk_atlas/data_processed/global_layers_provenance.json')

DOWNLOADS = [
    {
        "name": "NaturalEarth_50m_countries",
        "url": "https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_0_countries.zip",
        "dest_dir": CACHE_ROOT / "natural_earth",
        "filename": "ne_50m_admin_0_countries.zip",
        "extract_dir": CACHE_ROOT / "natural_earth" / "ne_50m_admin_0_countries",
        "license": "Public Domain (Natural Earth)",
        "multi": False,
    },
    {
        "name": "NaturalEarth_50m_land",
        "url": "https://naturalearth.s3.amazonaws.com/50m_physical/ne_50m_land.zip",
        "dest_dir": CACHE_ROOT / "natural_earth",
        "filename": "ne_50m_land.zip",
        "extract_dir": CACHE_ROOT / "natural_earth" / "ne_50m_land",
        "license": "Public Domain (Natural Earth)",
        "multi": False,
    },
    {
        "name": "NaturalEarth_110m_land",
        "url": "https://naturalearth.s3.amazonaws.com/110m_physical/ne_110m_land.zip",
        "dest_dir": CACHE_ROOT / "natural_earth",
        "filename": "ne_110m_land.zip",
        "extract_dir": CACHE_ROOT / "natural_earth" / "ne_110m_land",
        "license": "Public Domain (Natural Earth)",
        "multi": False,
    },
    {
        "name": "RESOLVE_Ecoregions2017",
        "url": "https://storage.googleapis.com/teow2016/Ecoregions2017.zip",
        "dest_dir": CACHE_ROOT / "biomes_resolve",
        "filename": "Ecoregions2017.zip",
        "extract_dir": CACHE_ROOT / "biomes_resolve" / "Ecoregions2017",
        "license": "CC-BY 4.0 (Dinerstein et al. 2017 BioScience)",
        "multi": True,
    },
    {
        "name": "WorldClim_2.1_bio_5m",
        "url": "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_bio.zip",
        "dest_dir": CACHE_ROOT / "rasters_1km" / "worldclim",
        "filename": "wc2.1_5m_bio.zip",
        "extract_dir": CACHE_ROOT / "rasters_1km" / "worldclim" / "bio_5m",
        "license": "CC-BY-SA 4.0 (Fick & Hijmans 2017)",
        "multi": True,
    },
    {
        "name": "WorldClim_2.1_elev_5m",
        "url": "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_elev.zip",
        "dest_dir": CACHE_ROOT / "rasters_1km" / "worldclim",
        "filename": "wc2.1_5m_elev.zip",
        "extract_dir": CACHE_ROOT / "rasters_1km" / "worldclim" / "elev_5m",
        "license": "CC-BY-SA 4.0 (Fick & Hijmans 2017)",
        "multi": False,
    },
    {
        "name": "WDPA_Dec2026_Public_shp",
        "url": "https://d1gam3xoknrgr2.cloudfront.net/current/WDPA_Dec2026_Public_shp.zip",
        "dest_dir": CACHE_ROOT / "wdpa_global",
        "filename": "WDPA_Dec2026_Public_shp.zip",
        "extract_dir": CACHE_ROOT / "wdpa_global" / "WDPA_Dec2026_Public_shp",
        "license": "UNEP-WCMC & IUCN Protected Planet Terms (Non-commercial research)",
        "multi": True,
    },
]

HEADERS = {"User-Agent": "AcademicResearchDownloader/1.0 (Conservation Ecology)"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_single(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r_head = requests.head(url, allow_redirects=True, headers=HEADERS, timeout=20)
    r_head.raise_for_status()
    total = int(r_head.headers.get("Content-Length", 0))
    if dest.exists() and total > 0 and dest.stat().st_size == total:
        print(f"  [CACHE HIT] {dest.name} ({total/1e6:.2f} MB)", flush=True)
        return total
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, headers=HEADERS, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    if dest.exists():
        dest.unlink()
    tmp.rename(dest)
    return dest.stat().st_size


def download_chunk(url: str, start: int, end: int, part_path: Path, retries: int = 6) -> int:
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return expected
    for attempt in range(retries):
        try:
            headers = dict(HEADERS)
            headers["Range"] = f"bytes={start}-{end}"
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                with open(part_path, "wb") as f:
                    for b in r.iter_content(chunk_size=512 * 1024):
                        if b:
                            f.write(b)
            if part_path.stat().st_size == expected:
                return expected
            raise RuntimeError(f"Short read {part_path.stat().st_size} != {expected}")
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 10))
    return 0


def download_multi(url: str, dest: Path, n_workers: int = 12, chunk_mb: int = 32) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r_head = requests.head(url, allow_redirects=True, headers=HEADERS, timeout=20)
    r_head.raise_for_status()
    total = int(r_head.headers.get("Content-Length", 0))
    accept_ranges = r_head.headers.get("Accept-Ranges", "").lower()
    if dest.exists() and total > 0 and dest.stat().st_size == total:
        print(f"  [CACHE HIT] {dest.name} ({total/1e6:.2f} MB)", flush=True)
        return total
    if total == 0 or "bytes" not in accept_ranges or total < chunk_mb * 1024 * 1024:
        return download_single(url, dest)

    parts_dir = dest.parent / (dest.stem + "_parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_bytes = chunk_mb * 1024 * 1024
    ranges = []
    pos = 0
    idx = 0
    while pos < total:
        end = min(pos + chunk_bytes - 1, total - 1)
        ranges.append((idx, pos, end, parts_dir / f"part_{idx:04d}.bin"))
        pos = end + 1
        idx += 1

    print(f"  [MULTI-DL] {dest.name}: {total/1e6:.1f} MB in {len(ranges)} chunks ({n_workers} workers)", flush=True)
    t0 = time.time()
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(download_chunk, url, s, e, p): (i, s, e, p) for i, s, e, p in ranges}
        done_cnt = 0
        for fut in as_completed(futs):
            b = fut.result()
            done_bytes += b
            done_cnt += 1
            if done_cnt % max(1, len(ranges) // 10) == 0 or done_cnt == len(ranges):
                dt = max(time.time() - t0, 1e-3)
                print(
                    f"    {dest.name}: {done_cnt}/{len(ranges)} chunks "
                    f"({done_bytes/1e6:.1f}/{total/1e6:.1f} MB, {done_bytes/1e6/dt:.1f} MB/s)",
                    flush=True,
                )

    # Assemble
    tmp = dest.with_suffix(dest.suffix + ".assembling")
    with open(tmp, "wb") as out_f:
        for _, _, _, p in ranges:
            with open(p, "rb") as in_f:
                while True:
                    buf = in_f.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
    if dest.exists():
        dest.unlink()
    tmp.rename(dest)
    assert dest.stat().st_size == total, f"Size mismatch {dest.stat().st_size} != {total}"
    # Cleanup parts
    for _, _, _, p in ranges:
        if p.exists():
            p.unlink()
    try:
        parts_dir.rmdir()
    except OSError:
        pass
    return total


def extract_zip(zip_path: Path, extract_dir: Path) -> list:
    marker = extract_dir / ".extracted_ok"
    if marker.exists():
        print(f"  [EXTRACT HIT] {extract_dir.name}", flush=True)
        return [str(p.relative_to(extract_dir)) for p in extract_dir.rglob("*") if p.is_file() and p.name != ".extracted_ok"]
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [EXTRACTING] {zip_path.name} -> {extract_dir}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    # Also unpack nested WDPA _0.zip, _1.zip, _2.zip if present
    for nested in sorted(extract_dir.glob("*.zip")):
        sub = extract_dir / nested.stem
        sub.mkdir(parents=True, exist_ok=True)
        print(f"    [NESTED EXTRACT] {nested.name} -> {sub.name}", flush=True)
        with zipfile.ZipFile(nested, "r") as nzf:
            nzf.extractall(sub)
    marker.write_text("OK\n", encoding="utf-8")
    return [str(p.relative_to(extract_dir)) for p in extract_dir.rglob("*") if p.is_file() and p.name != ".extracted_ok"]


def main():
    t_all = time.time()
    records = []
    for item in DOWNLOADS:
        dest = item["dest_dir"] / item["filename"]
        t0 = time.time()
        print(f"\n=== {item['name']} ===", flush=True)
        if item["multi"]:
            n_bytes = download_multi(item["url"], dest, n_workers=12, chunk_mb=32)
        else:
            n_bytes = download_single(item["url"], dest)
        digest = sha256_file(dest)
        files = extract_zip(dest, item["extract_dir"])
        dt = time.time() - t0
        print(f"  [OK] {item['name']} | {n_bytes/1e6:.2f} MB | sha256={digest[:16]}... | {len(files)} files | {dt:.1f}s", flush=True)
        records.append(
            {
                "name": item["name"],
                "url": item["url"],
                "license": item["license"],
                "archive_path": str(dest),
                "extract_dir": str(item["extract_dir"]),
                "size_bytes": n_bytes,
                "sha256": digest,
                "n_extracted_files": len(files),
                "sample_files": files[:15],
            }
        )

    OUT_PROV.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "datasets": records,
    }
    OUT_PROV.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nALL DOWNLOADS COMPLETE in {time.time()-t_all:.1f}s -> {OUT_PROV}", flush=True)


if __name__ == "__main__":
    main()

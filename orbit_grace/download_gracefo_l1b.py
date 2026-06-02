"""
Download GRACE-FO Level-1B data from GFZ ISDC.
Extracts GNV1B, SCA1B, ACT1B for selected satellite from .noLRI.tgz bundles.

Usage:
    python download_gracefo_l1b.py --start 2023-03-01 --end 2023-03-14
    python download_gracefo_l1b.py --start 2023-03-01 --end 2023-03-14 --sat D
    python download_gracefo_l1b.py --start 2023-03-01 --end 2023-03-14 --outdir my_data
"""

import argparse
import os
import ssl
import sys
import tarfile
import urllib.request
from datetime import datetime, timedelta

BASE_URL = "https://isdc-data.gfz.de/grace-fo/Level-1B/JPL/INSTRUMENT/RL04"
PRODUCTS = ["GNV1B", "SCA1B", "ACT1B"]


def download_with_progress(url, dest):
    """Download file with console progress bar."""
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(url, headers={"User-Agent": "Python/gracefo-dl"})
        resp = urllib.request.urlopen(req, timeout=120, context=ctx)
    except Exception as e:
        print(f"  FAILED: {e}")
        return False

    total = int(resp.headers.get("Content-Length", 0))
    downloaded = 0
    block = 1024 * 256

    with open(dest, "wb") as f:
        while True:
            chunk = resp.read(block)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded * 100 // total
                mb = downloaded / 1e6
                total_mb = total / 1e6
                sys.stdout.write(f"\r  {mb:.1f}/{total_mb:.1f} MB ({pct}%)")
                sys.stdout.flush()

    print()
    return True


def extract_products(tgz_path, outdir, satellite):
    """Extract only GNV1B, SCA1B, ACT1B for the selected satellite."""
    sat_tag = satellite.upper()
    extracted = []

    with tarfile.open(tgz_path, "r:gz") as tar:
        for member in tar.getmembers():
            name = os.path.basename(member.name)
            # Match product and satellite (e.g. ACT1B_2023-03-01_C_04.txt)
            for prod in PRODUCTS:
                if name.startswith(prod) and f"_{sat_tag}_" in name:
                    prod_dir = os.path.join(outdir, prod)
                    os.makedirs(prod_dir, exist_ok=True)
                    member.name = name  # flatten path
                    tar.extract(member, prod_dir)
                    extracted.append(f"{prod}/{name}")
                    break

    return extracted


def main():
    parser = argparse.ArgumentParser(description="Download GRACE-FO Level-1B data")
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD (inclusive)")
    parser.add_argument("--sat", default="C", choices=["C", "D"], help="Satellite (default: C)")
    parser.add_argument("--outdir", default="grace_data", help="Output directory (default: grace_data)")
    parser.add_argument("--keep-tgz", action="store_true", help="Keep .tgz files after extraction")
    args = parser.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")
    if end < start:
        print("Error: end date before start date")
        sys.exit(1)

    ndays = (end - start).days + 1
    print(f"GRACE-FO L1B downloader")
    print(f"  Range: {args.start} to {args.end} ({ndays} days)")
    print(f"  Satellite: {args.sat}")
    print(f"  Output: {args.outdir}/")
    print()

    os.makedirs(args.outdir, exist_ok=True)
    tgz_dir = os.path.join(args.outdir, "_tgz")
    os.makedirs(tgz_dir, exist_ok=True)

    day = start
    success = 0
    while day <= end:
        datestr = day.strftime("%Y-%m-%d")
        year = day.strftime("%Y")
        fname = f"gracefo_1B_{datestr}_RL04.ascii.noLRI.tgz"
        url = f"{BASE_URL}/{year}/{fname}"
        dest = os.path.join(tgz_dir, fname)

        print(f"[{datestr}] Downloading {fname}...")

        if os.path.exists(dest):
            print("  Already exists, skipping download.")
        else:
            if not download_with_progress(url, dest):
                day += timedelta(days=1)
                continue

        print(f"  Extracting {', '.join(PRODUCTS)} (sat {args.sat})...")
        extracted = extract_products(dest, args.outdir, args.sat)
        for f in extracted:
            print(f"    -> {f}")

        if not extracted:
            print("  WARNING: no matching files found in archive")

        if not args.keep_tgz:
            os.remove(dest)

        success += 1
        day += timedelta(days=1)

    # Clean up tgz dir if empty
    if not args.keep_tgz and os.path.isdir(tgz_dir) and not os.listdir(tgz_dir):
        os.rmdir(tgz_dir)

    print(f"\nDone. {success}/{ndays} days processed.")
    print(f"Data in: {os.path.abspath(args.outdir)}/")
    for prod in PRODUCTS:
        prod_dir = os.path.join(args.outdir, prod)
        if os.path.isdir(prod_dir):
            n = len(os.listdir(prod_dir))
            print(f"  {prod}: {n} files")


if __name__ == "__main__":
    main()
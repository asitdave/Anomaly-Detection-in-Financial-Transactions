"""Download the ULB credit-card fraud dataset from OpenML and verify it.

Usage:  python -m src.download_data          (from the repo root)

Steps: download the ARFF (OpenML file 1673544), verify its MD5 against the
checksum OpenML publishes, parse it, check row/fraud counts and the schema,
and write data/raw/creditcard.parquet for fast loading.
"""
import argparse
import hashlib
import sys

import pandas as pd
import requests

from src import config


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk_size=1 << 20):
                f.write(block)
    tmp.replace(dest)


def parse_arff(path):
    """Minimal ARFF reader for this all-numeric file (Class is nominal {'0','1'})."""
    names = []
    with open(path) as f:
        for n_header, line in enumerate(f, start=1):
            low = line.strip().lower()
            if low.startswith("@attribute"):
                names.append(line.split()[1])
            elif low.startswith("@data"):
                break
    df = pd.read_csv(path, skiprows=n_header, header=None, names=names, quotechar="'")
    df[config.TARGET] = df[config.TARGET].astype("int8")
    return df


def verify(df):
    assert list(df.columns) == config.RAW_COLS, f"unexpected columns: {list(df.columns)}"
    assert len(df) == config.EXPECTED_ROWS, f"expected {config.EXPECTED_ROWS} rows, got {len(df)}"
    n_fraud = int(df[config.TARGET].sum())
    assert n_fraud == config.EXPECTED_FRAUDS, f"expected {config.EXPECTED_FRAUDS} frauds, got {n_fraud}"


def main(force=False):
    if config.RAW_PARQUET.exists() and not force:
        df = pd.read_parquet(config.RAW_PARQUET)
        verify(df)
        print(f"{config.RAW_PARQUET} already present and valid ({len(df):,} rows).")
        return
    if force or not config.RAW_ARFF.exists() or md5sum(config.RAW_ARFF) != config.ARFF_MD5:
        print(f"Downloading {config.ARFF_URL} ...")
        download(config.ARFF_URL, config.RAW_ARFF)
    digest = md5sum(config.RAW_ARFF)
    if digest != config.ARFF_MD5:
        sys.exit(f"MD5 mismatch: got {digest}, expected {config.ARFF_MD5}")
    print(f"MD5 OK ({digest})")
    df = parse_arff(config.RAW_ARFF)
    verify(df)
    df.to_parquet(config.RAW_PARQUET, index=False)
    print(f"Wrote {config.RAW_PARQUET}: {len(df):,} rows, {int(df[config.TARGET].sum())} frauds.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    main(force=ap.parse_args().force)

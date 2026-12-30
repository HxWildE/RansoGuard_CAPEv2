"""Kaggle CPU Step 1: Build clean WinMET manifest CSV from Zenodo consensus JSON.

Run on Kaggle CPU (Accelerator: None, Internet: ON) — downloads ONLY the 4.12 MiB
``reports_consensus_label.json`` from Zenodo record 16414116 (no login required,
0 GPU quota!).

Verified real schema of ``reports_consensus_label.json``:
    {
      "reports_avclass_no_consensus": 1846,
      "reports_cape_no_consensus": 7256,
      "reports_both_no_consensus": 1241,
      "<sha256_hex>": {"avclass": "Agenttesla", "cape": "Barys"},
      ...
    }

Exports:
    winmet_manifest.csv  (columns: sample_id, family, label, avclass, cape)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import requests

ZENODO_RECORD = "16414116"
CONSENSUS_URL = (
    f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/reports_consensus_label.json/content"
)

INVALID_LABELS = {"", "(n/a)", "n/a", "none", "null", "unknown", "generic", "unlabeled"}

# Exact verified ransomware family allowlist (avoids substring false positives like
# "Agenttesla", "Snakelogger", "Snake", "Sagent", "Cryxos", "Crypterx", "Cryptoload"!)
EXACT_RANSOMWARE_FAMILIES = {
    "stop",
    "stopcrypt",
    "djvu",
    "virlock",
    "lockbit",
    "wannacry",
    "wannacryptor",
    "gandcrab",
    "petya",
    "notpetya",
    "badrabbit",
    "polyransom",
    "phobos",
    "dharma",
    "crysis",
    "cryptolocker",
    "cryptowall",
    "teslacrypt",
    "cerber",
    "locky",
    "avaddon",
    "babuk",
    "blackmatter",
    "hive",
    "hivecrypt",
    "mallox",
    "medusalocker",
    "rhysida",
    "ransomx",
    "ransomware",
    "thanos",
    "magniber",
    "spora",
    "xorist",
    "lokilocker",
    "cmlocker",
    "lockcrypt",
    "hydracrypt",
    "lebanacrypt",
    "crypren",
    "dcryptor",
    "matrix",
    "shade",
    "satan",
    "conti",
    "ryuk",
    "revil",
    "sodinokibi",
    "darkside",
    "blackcat",
    "alphv",
    "blackbasta",
    "clop",
    "cl0p",
    "maze",
    "makop",
    "egregor",
    "netwalker",
    "royal",
    "akira",
    "bianlian",
    "chaos",
    "globeimposter",
    "jigsaw",
    "nemty",
    "nefilim",
    "suncrypt",
    "pysa",
    "mespinoza",
    "snatch",
    "ragnarlocker",
    "noescape",
    "8base",
    "incransom",
    "bitpaymer",
    "doppelpaymer",
    "wastedlocker",
    "mountlocker",
    "cuba",
    "scarab",
    "hermes",
    "sage",
    "samsam",
    "zeppelin",
}


def normalize_report_id(raw_id: Any) -> str:
    """Normalize report ID (strip directory path and trailing .json)."""
    text = str(raw_id).strip().replace("\\", "/").split("/")[-1]
    if text.lower().endswith(".json"):
        text = text[:-5]
    return text.strip().lower()


def clean_label_str(val: Any) -> str:
    return str(val or "").strip().lower()


def classify_consensus_entry(entry: dict[str, Any]) -> tuple[int, str, str, str] | None:
    """Map one ``{"avclass": ..., "cape": ...}`` dict to ``(label, family, av, cape)``.

    Returns:
        - ``(1, family, av, cape)`` if either AVClass or CAPEv2 matches the exact
          verified ransomware allowlist.
        - ``(0, family, av, cape)`` if at least one valid non-ransomware label exists.
        - ``None`` if both AVClass and CAPEv2 are missing / ``(n/a)`` / invalid.
    """
    av = clean_label_str(entry.get("avclass"))
    cp = clean_label_str(entry.get("cape"))
    av_ok = av not in INVALID_LABELS
    cp_ok = cp not in INVALID_LABELS

    if not av_ok and not cp_ok:
        return None

    # Prefer AVClass if both match ransomware, else whichever matched
    if av_ok and av in EXACT_RANSOMWARE_FAMILIES:
        return (1, av, av, cp)
    if cp_ok and cp in EXACT_RANSOMWARE_FAMILIES:
        return (1, cp, av, cp)

    # Non-ransomware malware family (label=0): prefer AVClass, fallback to CAPEv2
    fam = av if av_ok else cp
    return (0, fam, av, cp)


def build_manifest_from_consensus(
    consensus_data: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build clean manifest rows strictly from ``reports_consensus_label.json``."""
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for raw_id, val in consensus_data.items():
        # Skip integer summary keys: reports_avclass_no_consensus, etc.
        if not isinstance(val, dict):
            stats["skipped_metadata_keys"] += 1
            continue

        sid = normalize_report_id(raw_id)
        if not sid:
            stats["dropped_invalid_id"] += 1
            continue

        res = classify_consensus_entry(val)
        if res is None:
            stats["dropped_both_na"] += 1
            continue

        lbl, fam, av, cp = res
        rows.append(
            {
                "sample_id": sid,
                "family": fam,
                "label": lbl,
                "avclass": av,
                "cape": cp,
            }
        )
        stats[f"kept_label_{lbl}"] += 1

    rows.sort(key=lambda r: str(r["sample_id"]))
    stats["total_rows"] = len(rows)
    return rows, dict(stats)


def download_consensus_json(dst: Path, force: bool = False) -> Path:
    """Download the 4.12 MiB consensus label JSON from Zenodo 16414116."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force:
        print(f"[download] Using cached {dst} ({dst.stat().st_size / 1024**2:.2f} MiB)")
        return dst
    print("[download] Fetching reports_consensus_label.json (~4.12 MiB) ...")
    with requests.get(CONSENSUS_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with dst.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"[download] Saved {dst} ({dst.stat().st_size / 1024**2:.2f} MiB)")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WinMET manifest CSV from Zenodo consensus JSON.")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/winmet_labels"))
    parser.add_argument("--out-csv", type=Path, default=Path("winmet_manifest.csv"))
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    json_path = download_consensus_json(
        args.work_dir / "reports_consensus_label.json", force=args.force_download
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected dict in consensus JSON, got {type(data).__name__}.")

    rows, stats = build_manifest_from_consensus(data)
    if len(rows) == 0:
        raise RuntimeError("Manifest produced 0 rows! Aborting before any volume download.")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_id", "family", "label", "avclass", "cape"]
        )
        writer.writeheader()
        writer.writerows(rows)

    fam_pos = Counter(r["family"] for r in rows if r["label"] == 1)
    fam_neg = Counter(r["family"] for r in rows if r["label"] == 0)
    print("[done] Stats:", stats)
    print(f"[done] Unique ransomware families (label=1): {len(fam_pos)} | Top 15: {fam_pos.most_common(15)}")
    print(f"[done] Unique non-ransomware families (label=0): {len(fam_neg)} | Top 10: {fam_neg.most_common(10)}")
    print(f"[done] Wrote {args.out_csv} ({len(rows):,} rows)")


if __name__ == "__main__":
    main()

"""Kaggle CPU Step 1: Build clean WinMET manifest CSV from the 3 tiny Zenodo label JSONs.

Run on Kaggle CPU (Accelerator: None, Internet: ON) — uses ~56 MiB total download,
0 GPU quota! Downloads directly from Zenodo record 16414116 (no login required).

Exports:
    winmet_manifest.csv  (columns: sample_id, family, label, source, raw_label)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import requests

ZENODO_RECORD = "16414116"
LABEL_FILES: dict[str, str] = {
    "reports_consensus_label.json": (
        f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/reports_consensus_label.json/content"
    ),
    "avclass_report_to_label_mapping.json": (
        f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/avclass_report_to_label_mapping.json/content"
    ),
    "cape_report_to_label_mapping.json": (
        f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/cape_report_to_label_mapping.json/content"
    ),
}

# Known benign / generic noise labels to drop when building clean family labels
GENERIC_NOISE = {
    "",
    "none",
    "null",
    "unknown",
    "unlabeled",
    "unlabelled",
    "generic",
    "malware",
    "malicious",
    "suspicious",
    "singleton",
    "gen",
    "agent",
    "trojan",
    "heuristic",
    "heur",
    "packed",
    "injector",
    "dropper",
    "downloader",
    "variant",
}

BENIGN_LABELS = {"benign", "goodware", "clean", "legitimate", "whitelisted", "normal"}

# Curated keywords/aliases identifying ransomware families in WinMET / AVClass / CAPEv2
RANSOMWARE_KEYWORDS = (
    "ransom",
    "lockbit",
    "conti",
    "ryuk",
    "wannacry",
    "wcry",
    "wannacrypt",
    "revil",
    "sodinokibi",
    "darkside",
    "blackcat",
    "alphv",
    "blackbasta",
    "clop",
    "cl0p",
    "cerber",
    "locky",
    "gandcrab",
    "maze",
    "dharma",
    "crysis",
    "phobos",
    "stop",
    "djvu",
    "makop",
    "medusalocker",
    "ragnar",
    "egregor",
    "netwalker",
    "avaddon",
    "babuk",
    "hive",
    "royal",
    "akira",
    "play",
    "bianlian",
    "chaos",
    "teslacrypt",
    "cryptolocker",
    "cryptowall",
    "petya",
    "notpetya",
    "badRabbit",
    "badrabbit",
    "globeimposter",
    "magniber",
    "jigsaw",
    "nemty",
    "nefilim",
    "suncrypt",
    "pysa",
    "mespinoza",
    "snatch",
    "ragnarlocker",
    "blackmatter",
    "vice",
    "vicesociety",
    "noescape",
    "rhysida",
    "8base",
    "incransom",
    "mallox",
    "targetcompany",
    "bitpaymer",
    "doppelpaymer",
    "wastedlocker",
    "hades",
    "phoenix",
    "mountlocker",
    "cuba",
    "avalanche",
    "lorry",
    "shade",
    "matrix",
    "rapid",
    "satan",
    "scarab",
    "hermes",
    "sage",
    "spora",
    "samas",
    "samsam",
    "zeppelin",
    "thanos",
    "ekans",
    "snake",
)


def normalize_report_id(raw_id: Any) -> str:
    """Normalize a report key (strip path and .json suffix if present)."""
    text = str(raw_id).strip()
    text = text.replace("\\", "/").split("/")[-1]
    if text.lower().endswith(".json"):
        text = text[:-5]
    return text.strip()


def normalize_family_token(raw_label: Any) -> str:
    """Extract a lowercase alphanumeric family string from dict/list/string JSON values."""
    if raw_label is None:
        return ""
    if isinstance(raw_label, dict):
        for key in ("family", "label", "consensus", "name", "malware_family", "class"):
            if key in raw_label and raw_label[key]:
                return normalize_family_token(raw_label[key])
        return ""
    if isinstance(raw_label, list):
        for item in raw_label:
            tok = normalize_family_token(item)
            if tok and tok not in GENERIC_NOISE:
                return tok
        return ""
    s = str(raw_label).strip().lower()
    # Strip common AV prefixes/separators like "SINGLETON:xxx" or "ransom.lockbit"
    s = re.sub(r"^(singleton|fam|family|win32|win64|ransomware|ransom|trojan)[:._/-]+", "", s)
    s = re.sub(r"[^a-z0-9_]+", "_", s).strip("_")
    return s


def classify_label_and_family(raw_label: Any) -> tuple[int, str] | None:
    """Map a raw WinMET label to ``(binary_label, normalized_family)`` or ``None`` to drop.

    Returns:
        - ``(1, family)`` for clear ransomware families.
        - ``(0, family)`` for benign or clearly labeled non-ransomware families.
        - ``None`` for unlabeled, empty, or generic/ambiguous noise labels.
    """
    raw_str = str(raw_label).strip().lower() if raw_label is not None else ""
    fam = normalize_family_token(raw_label)

    if not fam or fam in GENERIC_NOISE:
        return None

    if fam in BENIGN_LABELS or raw_str in BENIGN_LABELS:
        return (0, "benign")

    # Check both raw string (preserves "ransom.xyz" hint) and normalized family
    combined = f"{raw_str} {fam}"
    for kw in RANSOMWARE_KEYWORDS:
        if kw in combined:
            return (1, fam)

    # Reject short/noisy numeric-only tokens
    if fam.isdigit() or len(fam) < 3:
        return None

    # Otherwise keep as clearly named non-ransomware malware family (label=0)
    return (0, fam)


def _extract_mapping(payload: Any) -> dict[str, Any]:
    """Convert either ``{report_id: label}`` dict or list-of-dicts into flat dict."""
    if isinstance(payload, dict):
        # Handle single-level {id: label} mappings cleanly
        return {normalize_report_id(k): v for k, v in payload.items()}
    if isinstance(payload, list):
        out: dict[str, Any] = {}
        for item in payload:
            if not isinstance(item, dict):
                continue
            rid = None
            for id_key in ("report_id", "id", "sample_id", "filename", "sha256", "name"):
                if id_key in item:
                    rid = normalize_report_id(item[id_key])
                    break
            if rid:
                out[rid] = item
        return out
    return {}


def download_label_jsons(work_dir: Path, force: bool = False) -> dict[str, Path]:
    """Download the 3 small Zenodo label JSONs (~55.5 MiB total)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname, url in LABEL_FILES.items():
        dst = work_dir / fname
        if dst.exists() and not force:
            print(f"[download] Using cached {dst} ({dst.stat().st_size / 1024**2:.2f} MiB)")
        else:
            print(f"[download] Fetching {fname} ...")
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with dst.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            print(f"[download] Saved {dst} ({dst.stat().st_size / 1024**2:.2f} MiB)")
        paths[fname] = dst
    return paths


def build_manifest(
    consensus_data: Any,
    avclass_data: Any,
    cape_data: Any,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merge label JSONs with precedence: consensus > cape > avclass."""
    sources = [
        ("consensus", _extract_mapping(consensus_data)),
        ("cape", _extract_mapping(cape_data)),
        ("avclass", _extract_mapping(avclass_data)),
    ]

    all_ids: set[str] = set()
    for _, mapping in sources:
        all_ids.update(mapping.keys())

    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    stats["total_unique_report_ids"] = len(all_ids)

    for rid in sorted(all_ids):
        chosen: tuple[int, str, str, str] | None = None
        for src_name, mapping in sources:
            if rid not in mapping:
                continue
            raw_val = mapping[rid]
            res = classify_label_and_family(raw_val)
            if res is not None:
                lbl, fam = res
                chosen = (lbl, fam, src_name, str(raw_val)[:120])
                break

        if chosen is None:
            stats["dropped_noise_or_unlabeled"] += 1
            continue

        lbl, fam, src_name, raw_preview = chosen
        rows.append(
            {
                "sample_id": rid,
                "family": fam,
                "label": lbl,
                "source": src_name,
                "raw_label": raw_preview,
            }
        )
        stats[f"kept_label_{lbl}"] += 1
        stats[f"source_{src_name}"] += 1

    return rows, dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WinMET manifest CSV from Zenodo JSONs.")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/winmet_labels"))
    parser.add_argument("--out-csv", type=Path, default=Path("winmet_manifest.csv"))
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    paths = download_label_jsons(args.work_dir, force=args.force_download)
    loaded: dict[str, Any] = {}
    for fname, path in paths.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        sample_keys = list(data.keys())[:3] if isinstance(data, dict) else data[:2]
        print(f"[schema] {fname}: type={type(data).__name__}, len={len(data)}, sample={str(sample_keys)[:180]}")
        loaded[fname] = data

    rows, stats = build_manifest(
        loaded["reports_consensus_label.json"],
        loaded["avclass_report_to_label_mapping.json"],
        loaded["cape_report_to_label_mapping.json"],
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_id", "family", "label", "source", "raw_label"]
        )
        writer.writeheader()
        writer.writerows(rows)

    fam_pos = Counter(r["family"] for r in rows if r["label"] == 1)
    fam_neg = Counter(r["family"] for r in rows if r["label"] == 0)
    print("\n[done] Stats:", stats)
    print(f"[done] Unique ransomware families (label=1): {len(fam_pos)} | Top 15: {fam_pos.most_common(15)}")
    print(f"[done] Unique non-ransomware families (label=0): {len(fam_neg)} | Top 10: {fam_neg.most_common(10)}")
    print(f"[done] Wrote {args.out_csv} ({len(rows):,} rows)")


if __name__ == "__main__":
    main()

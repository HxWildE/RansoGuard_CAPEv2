"""Kaggle CPU Step 2: Stream ONE WinMET .7z volume into a unified Parquet shard (no unpack!).

Run on Kaggle CPU (Accelerator: None, Internet: ON) — saves 100% of your GPU quota!
Downloads ONE ~2.4-2.5 GiB volume into /tmp/, reads JSON reports one-by-one straight
into RAM via ``7z e -so -pinfected`` + ``orjson``, collapses tight polling loops,
writes ``winmet_vol{N}.parquet`` (zstd), and ALWAYS deletes the .7z from /tmp/.

Quick test first:
    python 02_crush_winmet_volume.py --volume 1 --manifest winmet_manifest.csv --dry-run 20
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import requests

ZENODO_RECORD = "16414116"
ARCHIVE_PASSWORD = "infected"

UNIFIED_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("family", pa.string(), nullable=False),
        pa.field("label", pa.int8(), nullable=False),
        pa.field("api_seq", pa.list_(pa.string()), nullable=False),
        pa.field("delta_t_seq", pa.list_(pa.float32()), nullable=False),
        pa.field("cat_seq", pa.list_(pa.string()), nullable=False),
        pa.field("rep_seq", pa.list_(pa.int32()), nullable=False),
    ]
)


def parse_timestamp_seconds(val: Any) -> float | None:
    """Safely parse CAPEv2 timestamps (float epoch, int, or formatted datetime string)."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S,%f", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def collapse_repeats(
    api_seq: list[str],
    delta_t_seq: list[float],
    cat_seq: list[str],
    max_repeat_cap: int = 2,
) -> tuple[list[str], list[float], list[str], list[int]]:
    """Collapse consecutive identical API calls while preserving exact count & elapsed dt."""
    n = len(api_seq)
    out_apis: list[str] = []
    out_dts: list[float] = []
    out_cats: list[str] = []
    out_reps: list[int] = []

    i = 0
    while i < n:
        tok = api_seq[i]
        j = i + 1
        while j < n and api_seq[j] == tok:
            j += 1
        run_len = j - i
        if run_len <= max_repeat_cap:
            for k in range(i, j):
                out_apis.append(tok)
                out_dts.append(delta_t_seq[k])
                out_cats.append(cat_seq[k])
                out_reps.append(1)
        else:
            keep = max_repeat_cap - 1
            for k in range(i, i + keep):
                out_apis.append(tok)
                out_dts.append(delta_t_seq[k])
                out_cats.append(cat_seq[k])
                out_reps.append(1)
            tail = i + keep
            out_apis.append(tok)
            out_dts.append(float(sum(delta_t_seq[tail:j])))
            out_cats.append(cat_seq[tail])
            out_reps.append(j - tail)
        i = j

    return out_apis, out_dts, out_cats, out_reps


def parse_cape_report_bytes(
    raw_bytes: bytes,
    sample_id: str,
    family: str,
    label: int,
    max_repeat_cap: int = 2,
    max_calls: int = 2000,
) -> dict[str, Any] | None:
    """Parse one raw CAPEv2 JSON report in RAM into a unified RansoGuard schema row.

    Extracts ``(timestamp, pid, api, category)`` across ``behavior.processes[].calls[]``,
    sorts chronologically (tie-break by ``pid`` and original call index), computes
    non-negative ``delta_t_seq``, collapses tight polling loops, and caps length at
    ``max_calls``.
    """
    try:
        doc = orjson.loads(raw_bytes)
    except Exception:
        return None

    behavior = doc.get("behavior") if isinstance(doc, dict) else None
    processes = behavior.get("processes") if isinstance(behavior, dict) else None
    if not isinstance(processes, list) or not processes:
        return None

    events: list[tuple[float, int, int, str, str]] = []
    seq_counter = 0
    for proc in processes:
        if not isinstance(proc, dict):
            continue
        pid = int(proc.get("process_id") or proc.get("pid") or 0)
        calls = proc.get("calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            api = str(call.get("api") or "").strip()
            if not api:
                continue
            cat = str(call.get("category") or "").strip().lower()
            ts = parse_timestamp_seconds(call.get("timestamp") or call.get("time"))
            # Use +inf fallback only when timestamp is absent so valid timed calls sort first
            ts_sort = ts if ts is not None else float("inf")
            events.append((ts_sort, pid, seq_counter, api, cat))
            seq_counter += 1

    if not events:
        return None

    events.sort(key=lambda e: (e[0], e[1], e[2]))

    apis: list[str] = []
    dts: list[float] = []
    cats: list[str] = []
    prev_ts: float | None = None

    for ts_sort, _, _, api, cat in events:
        is_valid_ts = ts_sort != float("inf")
        if is_valid_ts and prev_ts is not None:
            dt = max(0.0, float(ts_sort - prev_ts))
        else:
            dt = 0.0
        if is_valid_ts:
            prev_ts = ts_sort
        apis.append(api)
        dts.append(dt)
        cats.append(cat)

    c_apis, c_dts, c_cats, c_reps = collapse_repeats(
        apis, dts, cats, max_repeat_cap=max_repeat_cap
    )
    if max_calls > 0 and len(c_apis) > max_calls:
        c_apis = c_apis[:max_calls]
        c_dts = c_dts[:max_calls]
        c_cats = c_cats[:max_calls]
        c_reps = c_reps[:max_calls]

    if not c_apis:
        return None

    return {
        "sample_id": str(sample_id),
        "family": str(family),
        "label": int(label),
        "api_seq": c_apis,
        "delta_t_seq": c_dts,
        "cat_seq": c_cats,
        "rep_seq": c_reps,
    }


def load_manifest(manifest_path: Path) -> dict[str, tuple[str, int]]:
    """Load ``sample_id -> (family, label)`` lookup map from winmet_manifest.csv."""
    lookup: dict[str, tuple[str, int]] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"].strip().lower()
            if sid:
                lookup[sid] = (row["family"].strip(), int(row["label"]))
    return lookup


def download_volume(volume: int, tmp_dir: Path) -> Path:
    """Download one WinMET .7z volume into /tmp/ with live progress logs."""
    fname = f"WinMET_volume_{volume}.7z"
    url = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{fname}/content"
    dst = tmp_dir / fname
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Streaming {url} -> {dst} ...", flush=True)
    t0 = time.perf_counter()
    bytes_done = 0
    next_report_mb = 250.0
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total_mb = int(r.headers.get("Content-Length", 0)) / (1024**2)
        with dst.open("wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bytes_done += len(chunk)
                    mb_now = bytes_done / (1024**2)
                    if mb_now >= next_report_mb:
                        elapsed = max(time.perf_counter() - t0, 1e-3)
                        speed = mb_now / elapsed
                        print(
                            f"  [download] {mb_now:.0f}/{total_mb:.0f} MiB "
                            f"({speed:.2f} MiB/s, elapsed {elapsed/60:.1f} min)",
                            flush=True,
                        )
                        next_report_mb += 250.0
    mb = dst.stat().st_size / (1024**2)
    print(f"[download] Done: {mb:.1f} MiB in {(time.perf_counter() - t0)/60:.1f} min", flush=True)
    return dst


def list_json_members(archive_path: Path, password: str = ARCHIVE_PASSWORD) -> list[str]:
    """List JSON members inside an encrypted .7z archive without unpacking."""
    cmd = ["7z", "l", "-slt", f"-p{password}", str(archive_path)]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    members: list[str] = []
    for line in proc.stdout.splitlines():
        if line.startswith("Path = "):
            path = line[7:].strip()
            if path.lower().endswith(".json"):
                members.append(path)
    return members


def stream_member_bytes(
    archive_path: Path,
    member_path: str,
    password: str = ARCHIVE_PASSWORD,
) -> bytes:
    """Extract a single archive member straight into stdout RAM (never writes to disk)."""
    cmd = ["7z", "e", "-so", f"-p{password}", str(archive_path), member_path]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    return proc.stdout


def member_to_sample_id(member_path: str) -> str:
    name = member_path.replace("\\", "/").split("/")[-1]
    sid = name[:-5] if name.lower().endswith(".json") else name
    return sid.strip().lower()


def write_parquet_rows(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Write rows strictly conforming to UNIFIED_ARROW_SCHEMA with zstd compression."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [
        pa.array([r["sample_id"] for r in rows], type=pa.string()),
        pa.array([r["family"] for r in rows], type=pa.string()),
        pa.array([r["label"] for r in rows], type=pa.int8()),
        pa.array([r["api_seq"] for r in rows], type=pa.list_(pa.string())),
        pa.array([r["delta_t_seq"] for r in rows], type=pa.list_(pa.float32())),
        pa.array([r["cat_seq"] for r in rows], type=pa.list_(pa.string())),
        pa.array([r["rep_seq"] for r in rows], type=pa.list_(pa.int32())),
    ]
    table = pa.Table.from_arrays(arrays, schema=UNIFIED_ARROW_SCHEMA)
    pq.write_table(table, out_path, compression="zstd")


def describe_cape_sample(raw_bytes: bytes) -> str:
    """Return a concise diagnostic preview of one raw CAPEv2 report's JSON schema."""
    try:
        doc = orjson.loads(raw_bytes)
    except Exception as exc:
        return f"invalid JSON ({exc})"
    if not isinstance(doc, dict):
        return f"root type={type(doc).__name__}"
    beh = doc.get("behavior")
    beh_keys = list(beh.keys())[:10] if isinstance(beh, dict) else type(beh).__name__
    procs = beh.get("processes") if isinstance(beh, dict) else None
    proc_keys = None
    call_sample = None
    if isinstance(procs, list) and procs and isinstance(procs[0], dict):
        proc_keys = list(procs[0].keys())[:10]
        calls = procs[0].get("calls")
        if isinstance(calls, list) and calls:
            c0 = calls[0]
            if isinstance(c0, dict):
                call_sample = {k: str(v)[:40] for k, v in list(c0.items())[:8]}
    return (
        f"top_keys={list(doc.keys())[:10]} | behavior_keys={beh_keys} "
        f"| proc0_keys={proc_keys} | call0={call_sample}"
    )


def extract_batch_and_parse(
    archive_path: Path,
    members: list[str],
    manifest: dict[str, tuple[str, int]],
    batch_dir: Path,
    password: str,
    max_repeat_cap: int,
    max_calls: int,
    log_first_schema: bool = False,
) -> tuple[list[dict[str, Any]], int, str | None]:
    """Extract one small batch of matched JSONs, parse in RAM, and wipe immediately.

    Avoids O(N^2) solid-.7z decompression while keeping peak scratch disk tiny.
    """
    batch_dir.mkdir(parents=True, exist_ok=True)
    listfile = batch_dir / "_batch_list.txt"
    listfile.write_text("\n".join(members), encoding="utf-8")

    parsed_rows: list[dict[str, Any]] = []
    corrupt = 0
    schema_preview: str | None = None
    try:
        cmd = ["7z", "e", "-y", f"-p{password}", f"-o{batch_dir}", str(archive_path), f"@{listfile}"]
        subprocess.run(cmd, check=False, capture_output=True)
        for member in members:
            fname = member.replace("\\", "/").split("/")[-1]
            fpath = batch_dir / fname
            if not fpath.exists():
                corrupt += 1
                continue
            try:
                raw = fpath.read_bytes()
            finally:
                # Immediately delete extracted JSON to keep disk near zero
                if fpath.exists():
                    fpath.unlink()
            if log_first_schema and schema_preview is None:
                schema_preview = describe_cape_sample(raw)
                print(f"[cape-schema] {schema_preview}", flush=True)
            sid = member_to_sample_id(member)
            fam, lbl = manifest[sid]
            row = parse_cape_report_bytes(
                raw,
                sample_id=sid,
                family=fam,
                label=lbl,
                max_repeat_cap=max_repeat_cap,
                max_calls=max_calls,
            )
            if row is None:
                corrupt += 1
            else:
                parsed_rows.append(row)
    finally:
        shutil.rmtree(batch_dir, ignore_errors=True)
    return parsed_rows, corrupt, schema_preview


def main() -> None:
    parser = argparse.ArgumentParser(description="Crush one WinMET .7z volume to Parquet.")
    parser.add_argument("--volume", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-parquet", type=Path, default=None)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/winmet_stream"))
    parser.add_argument("--max-repeat-cap", type=int, default=2)
    parser.add_argument("--max-calls", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=200, help="Matched reports per 7z pass (0 = pipe 1-by-1 via -so).")
    parser.add_argument("--dry-run", type=int, default=0, help="Process at most N matched reports.")
    parser.add_argument("--force", action="store_true", help="Re-run even if out-parquet already exists.")
    parser.add_argument("--keep-archive", action="store_true", help="Keep .7z after run (debug only).")
    args = parser.parse_args()

    if shutil.which("7z") is None:
        raise RuntimeError("`7z` binary not found. On Kaggle CPU run: !apt-get install -y p7zip-full")

    out_path = args.out_parquet or Path(f"winmet_vol{args.volume}.parquet")
    if out_path.exists() and not args.force and args.dry_run == 0:
        print(f"[resume] {out_path} already exists ({out_path.stat().st_size / 1024**2:.2f} MiB) — skipping!")
        return

    manifest = load_manifest(args.manifest)
    if not manifest:
        raise RuntimeError(
            f"Manifest {args.manifest} has 0 labeled sample IDs! Refusing to download archive."
        )
    print(f"[manifest] Loaded {len(manifest):,} labeled sample IDs.", flush=True)

    archive_path = download_volume(args.volume, args.tmp_dir)
    rows: list[dict[str, Any]] = []
    skipped_unlabeled = 0
    skipped_corrupt = 0

    try:
        members = list_json_members(archive_path)
        print(f"[archive] Volume {args.volume} contains {len(members):,} JSON reports.", flush=True)
        print(f"[archive] Sample member paths: {members[:3]}", flush=True)
        matched = [m for m in members if member_to_sample_id(m) in manifest]
        skipped_unlabeled = len(members) - len(matched)
        if args.dry_run > 0:
            matched = matched[: args.dry_run]
        print(f"[archive] Matched {len(matched):,} labeled reports (skipped {skipped_unlabeled:,} unlabeled).", flush=True)

        t0 = time.perf_counter()
        if args.batch_size <= 0:
            # Strict pure-RAM pipe mode (1 file per call via 7z e -so)
            for idx, member in enumerate(matched, start=1):
                sid = member_to_sample_id(member)
                fam, lbl = manifest[sid]
                try:
                    raw = stream_member_bytes(archive_path, member)
                except subprocess.CalledProcessError:
                    skipped_corrupt += 1
                    continue
                parsed = parse_cape_report_bytes(
                    raw, sample_id=sid, family=fam, label=lbl,
                    max_repeat_cap=args.max_repeat_cap, max_calls=args.max_calls,
                )
                if parsed is None:
                    skipped_corrupt += 1
                else:
                    rows.append(parsed)
                if idx % 100 == 0 or idx == len(matched):
                    print(
                        f"  [progress] {idx:,}/{len(matched):,} | kept={len(rows):,} "
                        f"| corrupt={skipped_corrupt:,} | elapsed={time.perf_counter() - t0:.1f}s"
                    )
        else:
            # Fast single-pass batched mode: tiny temp dir wiped after every batch
            batch_dir = args.tmp_dir / f"batch_vol{args.volume}"
            logged_schema = False
            for start in range(0, len(matched), args.batch_size):
                chunk = matched[start : start + args.batch_size]
                chunk_rows, chunk_bad, preview = extract_batch_and_parse(
                    archive_path, chunk, manifest, batch_dir,
                    ARCHIVE_PASSWORD, args.max_repeat_cap, args.max_calls,
                    log_first_schema=not logged_schema,
                )
                if preview is not None:
                    logged_schema = True
                rows.extend(chunk_rows)
                skipped_corrupt += chunk_bad
                done = min(start + len(chunk), len(matched))
                print(
                    f"  [progress] {done:,}/{len(matched):,} | kept={len(rows):,} "
                    f"| corrupt={skipped_corrupt:,} | elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
                # Fail fast after first batch if 0 reports parsed!
                if start == 0 and len(rows) == 0:
                    raise RuntimeError(
                        f"First batch yielded 0 valid reports! Schema preview: {preview}"
                    )

        if not rows:
            raise RuntimeError("No valid reports parsed! Check manifest ID normalization.")
        write_parquet_rows(rows, out_path)
        mb = out_path.stat().st_size / (1024**2)
        print(
            f"\n[done] Wrote {out_path} ({mb:.2f} MiB, {len(rows):,} rows | "
            f"unlabeled={skipped_unlabeled:,}, corrupt/empty={skipped_corrupt:,})"
        )
    finally:
        if not args.keep_archive and archive_path.exists():
            archive_path.unlink()
            print(f"[cleanup] Deleted temporary archive: {archive_path}")


if __name__ == "__main__":
    main()

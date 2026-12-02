"""Streaming conversion of raw LANL text logs into day-partitioned ZSTD Parquet.

The source is read in line-aligned blocks, so peak memory depends on `block_bytes`, not on the file.
A directory with existing `day=*` partitions is refused unless replaced: parts would mix two runs.
"""

from __future__ import annotations

import gzip
import logging
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Literal, cast

import polars as pl

from authbench.ingest.download import free_space_bytes, require_free_space
from authbench.parse.clean import DropCounts, clean_auth
from authbench.parse.schema import RAW_AUTH_COLUMNS

logger = logging.getLogger(__name__)

# Decompressed text per block (about 2M LANL auth rows).
DEFAULT_BLOCK_BYTES = 128 * 1024 * 1024

# ZSTD Parquet over raw uncompressed text, measured on the demo; used only for the disk warning.
PARQUET_TO_RAW_TEXT_RATIO = 0.22

_READ_CHUNK_BYTES = 4 * 1024 * 1024


@dataclass
class ConversionReport:
    n_rows_in: int = 0
    n_rows_out: int = 0
    n_batches: int = 0
    peak_rss_bytes: int = 0
    drop_counts: DropCounts = field(default_factory=DropCounts)
    # Set for a day-window run; rows outside it are excluded, not dropped, so not in `drop_counts`.
    day_range: tuple[int, int] | None = None
    n_rows_out_of_range: int = 0
    stopped_early: bool = False

    @property
    def is_partial(self) -> bool:
        return self.day_range is not None


def _current_rss_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except ImportError:  # pragma: no cover - psutil is a declared dependency
        return 0


def _open_maybe_gzip(src_path: Path) -> IO[bytes]:
    """Open `src_path` for binary reading, decompressing gzip (detected by magic bytes)."""
    with src_path.open("rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        return cast("IO[bytes]", gzip.open(src_path, "rb"))
    return src_path.open("rb")


def iter_line_blocks(src_path: Path, block_bytes: int = DEFAULT_BLOCK_BYTES) -> Iterator[bytes]:
    """Yield the file's bytes in blocks of about `block_bytes`, each ending on a newline.

    At most one block plus the current line's tail is resident; a longer line extends its block.
    """
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive, got {block_bytes}.")

    read_size = min(_READ_CHUNK_BYTES, block_bytes)
    buffer = bytearray()
    with _open_maybe_gzip(src_path) as handle:
        while True:
            chunk = handle.read(read_size)
            if not chunk:
                break
            buffer += chunk
            while len(buffer) >= block_bytes:
                cut = buffer.rfind(b"\n", 0, block_bytes)
                if cut == -1:
                    # A line longer than block_bytes: extend to its end (read more if needed).
                    cut = buffer.find(b"\n", block_bytes)
                    if cut == -1:
                        break
                yield bytes(buffer[: cut + 1])
                del buffer[: cut + 1]

    if buffer.strip():
        yield bytes(buffer)


def _parse_block(block: bytes) -> pl.DataFrame:
    """Parse one raw block into the 9 raw auth columns.

    `time` is cast non-strictly: a malformed one becomes null, which `clean_auth` drops and counts.
    """
    frame = pl.read_csv(
        block,
        has_header=False,
        new_columns=RAW_AUTH_COLUMNS,
        schema_overrides=dict.fromkeys(RAW_AUTH_COLUMNS, pl.Utf8),
        truncate_ragged_lines=True,
    )
    # Drop any extra `column_10` so every block has the same schema.
    return frame.select(RAW_AUTH_COLUMNS).with_columns(pl.col("time").cast(pl.Int64, strict=False))


class ExistingOutputError(FileExistsError):
    """Raised when `out_dir` already holds day partitions and replacing them was not asked for."""


def _existing_partitions(out_dir: Path) -> list[Path]:
    return sorted(path for path in out_dir.glob("day=*") if path.is_dir())


def estimate_parquet_bytes(
    src_path: Path, *, days: tuple[int, int] | None = None, total_days: int = 58
) -> int:
    """Rough Parquet size for `src_path`, for the disk warning only.

    Assumes a 10x gzip expansion and, with `days`, events spread evenly across days.
    """
    compressed_bytes = src_path.stat().st_size
    with src_path.open("rb") as probe:
        is_gzip = probe.read(2) == b"\x1f\x8b"
    raw_text_bytes = compressed_bytes * 10 if is_gzip else compressed_bytes
    fraction = 1.0 if days is None else min(1.0, (days[1] - days[0] + 1) / max(1, total_days))
    return int(raw_text_bytes * PARQUET_TO_RAW_TEXT_RATIO * fraction)


def to_parquet_partitioned(
    src_path: Path,
    out_dir: Path,
    *,
    block_bytes: int = DEFAULT_BLOCK_BYTES,
    compression: Literal["lz4", "uncompressed", "snappy", "gzip", "brotli", "zstd"] = "zstd",
    check_disk_space: bool = True,
    days: tuple[int, int] | None = None,
    overwrite: bool = False,
) -> ConversionReport:
    """Convert headerless CSV (plain or gzip) to Parquet partitioned by `day=<D>` under `out_dir`.

    `days=(first, last)` keeps that inclusive window of `time // 86400`; other rows count as out of
    range, not as drops. `overwrite=True` deletes existing `day=*` partitions and nothing else.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    if days is not None and days[0] > days[1]:
        raise ValueError(f"days must be (first, last) with first <= last, got {days}.")

    existing = _existing_partitions(out_dir)
    if existing and not overwrite:
        raise ExistingOutputError(
            f"{out_dir} already holds {len(existing)} day partitions. Converting into it would "
            "leave every part this run does not rewrite in place, mixed with the new ones. "
            "Pass overwrite=True (--overwrite) to replace them, or choose an empty directory."
        )
    # Before the disk check: the partitions being replaced free their space.
    for partition in existing:
        shutil.rmtree(partition)
    if existing:
        logger.info("Removed %d existing day partitions from %s.", len(existing), out_dir)

    if check_disk_space:
        # The estimate is coarse: always logged, then checked.
        estimated = estimate_parquet_bytes(src_path, days=days)
        logger.info(
            "Estimated Parquet output: ~%.1f GB (%.1f GB free on the destination volume).",
            estimated / 1e9,
            free_space_bytes(out_dir) / 1e9,
        )
        require_free_space(out_dir, estimated, what=f"converting {src_path.name}")

    report = ConversionReport(day_range=days)
    id_offset = 0
    highest_day_seen = -1
    source_is_time_ordered = True

    for batch_idx, block in enumerate(iter_line_blocks(src_path, block_bytes)):
        raw_batch = _parse_block(block)
        report.n_rows_in += raw_batch.height

        typed_lazy, batch_drops = clean_auth(raw_batch.lazy(), id_offset=id_offset)
        typed = typed_lazy.collect()
        # Advanced by the raw height so `event_id` identifies a source row whatever the day window.
        id_offset += raw_batch.height

        report.drop_counts.malformed_user_domain += batch_drops.malformed_user_domain
        report.drop_counts.null_time += batch_drops.null_time

        if days is not None and typed.height:
            block_min_day = int(typed["day"].min())  # type: ignore[arg-type]
            block_max_day = int(typed["day"].max())  # type: ignore[arg-type]
            if block_max_day < highest_day_seen:
                source_is_time_ordered = False
            highest_day_seen = max(highest_day_seen, block_max_day)

            in_range = typed.filter(pl.col("day").is_between(days[0], days[1]))
            report.n_rows_out_of_range += typed.height - in_range.height
            typed = in_range

            # Stop once a block starts past the window, only while the source has been time-ordered.
            if source_is_time_ordered and block_min_day > days[1]:
                report.stopped_early = True
                logger.info(
                    "Reached day %d, past the requested window %s — stopping early.",
                    block_min_day,
                    days,
                )
                report.n_batches += 1
                break

        report.n_rows_out += typed.height

        for day_value, day_df in typed.partition_by("day", as_dict=True).items():
            day = day_value[0] if isinstance(day_value, tuple) else day_value
            day_dir = out_dir / f"day={day}"
            day_dir.mkdir(parents=True, exist_ok=True)
            day_df.write_parquet(
                day_dir / f"part-{batch_idx:06d}.parquet",
                compression=compression,
            )

        report.n_batches += 1
        report.peak_rss_bytes = max(report.peak_rss_bytes, _current_rss_bytes())

        if report.n_batches % 50 == 0:
            logger.info(
                "%d blocks, %d rows converted, peak RSS %.2f GB",
                report.n_batches,
                report.n_rows_out,
                report.peak_rss_bytes / 1e9,
            )

    return report


class PartialConversionError(ValueError):
    """Raised when a day-restricted conversion is reconciled against the full-dataset row count."""


def verify_row_count(report: ConversionReport, expected_rows: int) -> None:
    """Abort unless rows kept plus counted drops equal `expected_rows`; refuse a partial run."""
    if report.is_partial:
        raise PartialConversionError(
            f"This conversion was restricted to days {report.day_range}: "
            f"{report.n_rows_out:,} rows kept, {report.n_rows_out_of_range:,} outside the "
            f"window, and the read {'stopped early' if report.stopped_early else 'ran to the end'}. "
            f"It cannot be reconciled against the full-dataset total of {expected_rows:,}. "
            "Drop --expected-rows (or pass 0) for partial conversions, and label every "
            "downstream number with the day window it came from."
        )

    accounted_for = report.n_rows_out + report.drop_counts.total
    if accounted_for != expected_rows:
        raise ValueError(
            f"Row count mismatch: {accounted_for} accounted for "
            f"({report.n_rows_out} kept + {report.drop_counts.total} dropped), "
            f"expected {expected_rows}. Aborting."
        )

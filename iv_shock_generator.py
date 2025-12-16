"""
IV Shock Generator

Generates implied volatility (IV) shocks from historical vol surface data
for market risk scenario analysis.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import structlog

if TYPE_CHECKING:
    from collections.abc import Sequence

# Configure structured logging
structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(0),  # DEBUG level
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)


class ShockType(Enum):
    """Enumeration of supported shock calculation types."""

    ABSOLUTE = "absolute"
    RELATIVE = "relative"


@dataclass(frozen=True)
class GridPoint:
    """Represents a unique point on the vol surface grid."""

    rf_id: str
    moneyness: float
    maturity_days: int
    tenor: str


@dataclass
class ShockResult:
    """Represents a calculated shock result."""

    scenario_num: int
    rf_id: str
    moneyness: float
    tenor: str
    shock: float


def load_ref_data(ref_data_path: Path) -> pd.DataFrame:
    """
    Load scenario reference data from CSV.

    Args:
        ref_data_path: Path to the reference data CSV file.

    Returns:
        DataFrame with scenario_num, from_date, to_date columns.
    """
    log = logger.bind(file=str(ref_data_path))
    log.info("loading_ref_data")

    df = pd.read_csv(
        ref_data_path,
        parse_dates=["from_date", "to_date"],
        dtype={"scenario_num": int},
    )

    log.info(
        "ref_data_loaded",
        num_scenarios=len(df),
        scenarios=df["scenario_num"].tolist(),
    )
    return df


def load_vol_data(vol_data_path: Path) -> pd.DataFrame:
    """
    Load vol surface data from CSV.

    Args:
        vol_data_path: Path to the vol surface data CSV file.

    Returns:
        DataFrame with vol surface data.
    """
    log = logger.bind(file=str(vol_data_path))
    log.info("loading_vol_data")

    df = pd.read_csv(
        vol_data_path,
        parse_dates=["as_of_date", "ts_date"],
        dtype={
            "rf_id": str,
            "moneyness": float,
            "maturity_days": int,
            "tenor": str,
            "implied_vol": float,
        },
    )

    log.info(
        "vol_data_loaded",
        num_records=len(df),
        rf_ids=df["rf_id"].unique().tolist(),
        date_range=[
            df["ts_date"].min().strftime("%Y-%m-%d"),
            df["ts_date"].max().strftime("%Y-%m-%d"),
        ],
    )
    return df


def get_vol(
    vol_data: pd.DataFrame,
    ts_date: date,
    rf_id: str,
    moneyness: float,
    maturity_days: int,
) -> float | None:
    """
    Retrieve implied volatility for a specific surface point.

    Args:
        vol_data: DataFrame containing vol surface data.
        ts_date: Time series date to look up.
        rf_id: Risk factor identifier.
        moneyness: Moneyness level.
        maturity_days: Days to maturity (precise lookup key).

    Returns:
        Implied volatility value or None if not found.
    """
    ts_date_pd = pd.Timestamp(ts_date)

    mask = (
        (vol_data["ts_date"] == ts_date_pd)
        & (vol_data["rf_id"] == rf_id)
        & (vol_data["moneyness"] == moneyness)
        & (vol_data["maturity_days"] == maturity_days)
    )

    filtered = vol_data.loc[mask, "implied_vol"]

    if filtered.empty:
        return None

    return float(filtered.iloc[0])


def calculate_shock(
    vol_from: float,
    vol_to: float,
    shock_type: ShockType,
) -> float | None:
    """
    Calculate shock value based on shock type.

    Args:
        vol_from: Implied vol at from_date.
        vol_to: Implied vol at to_date.
        shock_type: Type of shock calculation.

    Returns:
        Calculated shock value or None if calculation not possible.
    """
    if shock_type == ShockType.ABSOLUTE:
        return vol_to - vol_from
    elif shock_type == ShockType.RELATIVE:
        if vol_from == 0.0:
            return 0.0
        return (vol_to - vol_from) / vol_from
    return None


def gen_iv_shocks(
    as_of_date: date,
    rf_id_list: Sequence[str],
    ref_data: pd.DataFrame,
    in_file: pd.DataFrame,
    shock_type: ShockType,
    chunk_size: int = 50_000,
) -> pd.DataFrame:
    """
    Generate IV shocks for given scenarios and risk factors.

    Uses chunked vectorized processing for memory-efficient handling of large datasets.

    Args:
        as_of_date: Observation date for the analysis.
        rf_id_list: List of risk factor IDs to process.
        ref_data: Scenario reference data DataFrame.
        in_file: Input vol surface data DataFrame.
        shock_type: Type of shock calculation ("absolute" or "relative").
        chunk_size: Number of grid points to process per chunk (controls memory usage).

    Returns:
        DataFrame with calculated shocks.
    """
    log = logger.bind(
        as_of_date=as_of_date.isoformat(),
        rf_id_list=list(rf_id_list),
        shock_type=shock_type.value,
        chunk_size=chunk_size,
    )
    log.info("starting_shock_generation")

    # Filter vol data to specified rf_id_list
    vol_data = in_file[in_file["rf_id"].isin(rf_id_list)]
    log.info("filtered_vol_data", num_records=len(vol_data))

    if vol_data.empty:
        log.warning("no_vol_data_for_rf_ids")
        return pd.DataFrame(
            columns=["scenario_num", "rf_id", "moneyness", "tenor", "shock"]
        )

    # Create MultiIndex for O(1) vol lookups
    # Drop duplicates to handle cases where same grid point has multiple entries
    # (keeps first occurrence, consistent with original implementation)
    vol_lookup = (
        vol_data.drop_duplicates(
            subset=["ts_date", "rf_id", "moneyness", "maturity_days"], keep="first"
        )
        .set_index(["ts_date", "rf_id", "moneyness", "maturity_days"])[
            ["implied_vol", "tenor"]
        ]
        .sort_index()
    )

    # Identify unique grid points as DataFrame
    grid_points = vol_data[
        ["rf_id", "moneyness", "maturity_days", "tenor"]
    ].drop_duplicates().reset_index(drop=True)
    num_grid_points = len(grid_points)
    log.info("identified_grid_points", num_points=num_grid_points)

    if ref_data.empty:
        log.warning("no_ref_data")
        return pd.DataFrame(
            columns=["scenario_num", "rf_id", "moneyness", "tenor", "shock"]
        )

    results: list[pd.DataFrame] = []
    total_skipped = 0

    # Process grid points in chunks to control memory
    for chunk_start in range(0, num_grid_points, chunk_size):
        chunk_end = min(chunk_start + chunk_size, num_grid_points)
        grid_chunk = grid_points.iloc[chunk_start:chunk_end]

        log.debug(
            "processing_chunk",
            chunk_start=chunk_start,
            chunk_end=chunk_end,
            chunk_size=len(grid_chunk),
        )

        # Cross-join grid chunk with scenarios
        grid_chunk = grid_chunk.assign(_key=1)
        ref_expanded = ref_data.assign(_key=1)
        cross = grid_chunk.merge(ref_expanded, on="_key").drop("_key", axis=1)

        # Build lookup keys for from_date and to_date
        from_keys = pd.MultiIndex.from_arrays([
            cross["from_date"],
            cross["rf_id"],
            cross["moneyness"],
            cross["maturity_days"],
        ])
        to_keys = pd.MultiIndex.from_arrays([
            cross["to_date"],
            cross["rf_id"],
            cross["moneyness"],
            cross["maturity_days"],
        ])

        # Vectorized lookups using reindex
        cross["vol_from"] = vol_lookup.reindex(from_keys)["implied_vol"].values
        cross["vol_to"] = vol_lookup.reindex(to_keys)["implied_vol"].values

        # Filter out rows where either vol is missing
        valid_mask = cross["vol_from"].notna() & cross["vol_to"].notna()
        skipped = (~valid_mask).sum()
        total_skipped += skipped
        valid = cross[valid_mask]

        if len(valid) == 0:
            continue

        # Vectorized shock calculation
        if shock_type == ShockType.ABSOLUTE:
            valid = valid.assign(shock=valid["vol_to"] - valid["vol_from"])
        elif shock_type == ShockType.RELATIVE:
            valid = valid.assign(
                shock=np.where(
                    valid["vol_from"] == 0.0,
                    0.0,
                    (valid["vol_to"] - valid["vol_from"]) / valid["vol_from"],
                )
            )

        # Select output columns
        chunk_result = valid[["scenario_num", "rf_id", "moneyness", "tenor", "shock"]]
        results.append(chunk_result)

    # Concatenate all chunk results
    if results:
        output = pd.concat(results, ignore_index=True)
    else:
        output = pd.DataFrame(
            columns=["scenario_num", "rf_id", "moneyness", "tenor", "shock"]
        )

    log.info(
        "shock_generation_complete",
        num_results=len(output),
        skipped_points=total_skipped,
    )

    return output


def gen_iv_shocks_streaming(
    as_of_date: date,
    rf_id_list: Sequence[str],
    ref_data: pd.DataFrame,
    in_file_path: Path,
    shock_type: ShockType,
    file_chunk_size: int = 500_000,
    rf_id_batch_size: int = 5,
    chunk_size: int = 50_000,
) -> pd.DataFrame:
    """
    Generate IV shocks by streaming through a large input file.

    Reads the input CSV in chunks and processes rf_ids in batches to control
    memory usage. Suitable for files with billions of rows.

    Args:
        as_of_date: Observation date for the analysis.
        rf_id_list: List of risk factor IDs to process.
        ref_data: Scenario reference data DataFrame.
        in_file_path: Path to input vol surface data CSV.
        shock_type: Type of shock calculation.
        file_chunk_size: Rows to read per file chunk (default 500K).
        rf_id_batch_size: Number of rf_ids to process per pass (default 5).
        chunk_size: Grid points per processing chunk (default 50K).

    Returns:
        DataFrame with calculated shocks.
    """
    log = logger.bind(
        as_of_date=as_of_date.isoformat(),
        num_rf_ids=len(rf_id_list),
        file_chunk_size=file_chunk_size,
        rf_id_batch_size=rf_id_batch_size,
    )
    log.info("starting_streaming_shock_generation")

    rf_id_set = set(rf_id_list)
    all_results: list[pd.DataFrame] = []

    # Process rf_ids in batches to control memory
    rf_id_batches = [
        list(rf_id_list)[i : i + rf_id_batch_size]
        for i in range(0, len(rf_id_list), rf_id_batch_size)
    ]

    for batch_idx, rf_id_batch in enumerate(rf_id_batches):
        batch_set = set(rf_id_batch)
        log.info(
            "processing_rf_id_batch",
            batch_num=batch_idx + 1,
            total_batches=len(rf_id_batches),
            rf_ids=rf_id_batch,
        )

        # Accumulate data for this batch of rf_ids by streaming through file
        batch_data_chunks: list[pd.DataFrame] = []

        for file_chunk in pd.read_csv(
            in_file_path,
            chunksize=file_chunk_size,
            parse_dates=["as_of_date", "ts_date"],
            dtype={
                "rf_id": str,
                "moneyness": float,
                "maturity_days": int,
                "tenor": str,
                "implied_vol": float,
            },
        ):
            # Filter to only this batch's rf_ids
            filtered = file_chunk[file_chunk["rf_id"].isin(batch_set)]
            if not filtered.empty:
                batch_data_chunks.append(filtered)

        if not batch_data_chunks:
            log.warning("no_data_for_rf_id_batch", rf_ids=rf_id_batch)
            continue

        # Combine all chunks for this rf_id batch
        batch_vol_data = pd.concat(batch_data_chunks, ignore_index=True)
        log.info(
            "batch_data_loaded",
            num_rows=len(batch_vol_data),
            memory_mb=batch_vol_data.memory_usage(deep=True).sum() / 1024 / 1024,
        )

        # Process this batch using the existing optimized function
        batch_result = gen_iv_shocks(
            as_of_date=as_of_date,
            rf_id_list=rf_id_batch,
            ref_data=ref_data,
            in_file=batch_vol_data,
            shock_type=shock_type,
            chunk_size=chunk_size,
        )

        if not batch_result.empty:
            all_results.append(batch_result)

        # Free memory
        del batch_vol_data
        del batch_data_chunks

    # Combine all results
    if all_results:
        output = pd.concat(all_results, ignore_index=True)
    else:
        output = pd.DataFrame(
            columns=["scenario_num", "rf_id", "moneyness", "tenor", "shock"]
        )

    log.info("streaming_shock_generation_complete", num_results=len(output))
    return output


def gen_iv_shocks_from_files(
    as_of_date: date,
    rf_id_list: Sequence[str],
    ref_data_path: Path,
    in_file_path: Path,
    out_file_path: Path,
    shock_type: ShockType,
    streaming: bool = False,
    rf_id_batch_size: int = 5,
) -> None:
    """
    Generate IV shocks from file inputs and write to output file.

    Args:
        as_of_date: Observation date for the analysis.
        rf_id_list: List of risk factor IDs to process.
        ref_data_path: Path to scenario reference data CSV.
        in_file_path: Path to input vol surface data CSV.
        out_file_path: Path for output shock data CSV.
        shock_type: Type of shock calculation.
        streaming: If True, stream large files instead of loading all at once.
        rf_id_batch_size: Number of rf_ids per batch when streaming (default 5).
    """
    log = logger.bind(
        as_of_date=as_of_date.isoformat(),
        ref_data_path=str(ref_data_path),
        in_file_path=str(in_file_path),
        out_file_path=str(out_file_path),
        streaming=streaming,
    )
    log.info("starting_iv_shock_generation_from_files")

    # Load reference data (small file)
    ref_data = load_ref_data(ref_data_path)

    if streaming:
        # Stream through large input file
        results = gen_iv_shocks_streaming(
            as_of_date=as_of_date,
            rf_id_list=rf_id_list,
            ref_data=ref_data,
            in_file_path=in_file_path,
            shock_type=shock_type,
            rf_id_batch_size=rf_id_batch_size,
        )
    else:
        # Load entire file (original behavior for smaller files)
        vol_data = load_vol_data(in_file_path)
        results = gen_iv_shocks(
            as_of_date=as_of_date,
            rf_id_list=rf_id_list,
            ref_data=ref_data,
            in_file=vol_data,
            shock_type=shock_type,
        )

    # Write output
    results.to_csv(out_file_path, index=False)
    log.info("output_written", num_records=len(results))


def parse_date(date_str: str) -> date:
    """Parse date string in YYYY-MM-DD format."""
    return date.fromisoformat(date_str)


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate IV shocks from historical vol surface data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --as-of-date 2024-01-05 --rf-ids SPX,NDX --ref-data scenarios.csv \\
           --in-file vol_surface.csv --out-file shocks.csv --shock-type absolute
        """,
    )

    parser.add_argument(
        "--as-of-date",
        type=parse_date,
        required=True,
        help="Observation date (YYYY-MM-DD format)",
    )
    parser.add_argument(
        "--rf-ids",
        type=str,
        required=True,
        help="Comma-separated list of risk factor IDs",
    )
    parser.add_argument(
        "--ref-data",
        type=Path,
        required=True,
        help="Path to scenario reference data CSV",
    )
    parser.add_argument(
        "--in-file",
        type=Path,
        required=True,
        help="Path to input vol surface data CSV",
    )
    parser.add_argument(
        "--out-file",
        type=Path,
        required=True,
        help="Path for output shock data CSV",
    )
    parser.add_argument(
        "--shock-type",
        type=str,
        choices=["absolute", "relative"],
        default="absolute",
        help="Shock calculation type (default: absolute)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Enable streaming mode for large input files (100GB+)",
    )
    parser.add_argument(
        "--rf-id-batch-size",
        type=int,
        default=5,
        help="Number of rf_ids to process per batch in streaming mode (default: 5)",
    )

    return parser.parse_args(args)


def main(args: Sequence[str] | None = None) -> int:
    """Main entry point."""
    parsed_args = parse_args(args)

    log = logger.bind(
        as_of_date=parsed_args.as_of_date.isoformat(),
        rf_ids=parsed_args.rf_ids,
        shock_type=parsed_args.shock_type,
        streaming=parsed_args.streaming,
    )
    log.info("iv_shock_generator_started")

    try:
        rf_id_list = [rf_id.strip() for rf_id in parsed_args.rf_ids.split(",")]
        shock_type = ShockType(parsed_args.shock_type)

        gen_iv_shocks_from_files(
            as_of_date=parsed_args.as_of_date,
            rf_id_list=rf_id_list,
            ref_data_path=parsed_args.ref_data,
            in_file_path=parsed_args.in_file,
            out_file_path=parsed_args.out_file,
            shock_type=shock_type,
            streaming=parsed_args.streaming,
            rf_id_batch_size=parsed_args.rf_id_batch_size,
        )

        log.info("iv_shock_generator_completed_successfully")
        return 0

    except FileNotFoundError as e:
        log.error("file_not_found", error=str(e))
        return 1
    except pd.errors.EmptyDataError as e:
        log.error("empty_data_file", error=str(e))
        return 1
    except Exception as e:
        log.exception("unexpected_error", error=str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())

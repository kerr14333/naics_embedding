"""Monthly QCEW employment by 2-digit NAICS sector x size class, on a CES-equivalent scope.

Input: establishment-level QCEW records, one row per establishment per quarter, with the
three monthly employment levels (pay period including the 12th, same reference period
as CES). Column names are configurable through `Cols`.

What "CES-equivalent" means here (scope adjustments to QCEW):
  * Agriculture out: private NAICS 11 is dropped except 1133 (logging), which CES
    publishes under Mining & Logging.
  * Private households out: NAICS 814 is dropped.
  * Government by ownership, not NAICS: federal/state/local records (own 1/2/3) go to
    CES government sectors 91/92/93 whatever their NAICS (e.g. public schools and
    hospitals, USPS), the way CES supersector 90 works. Set `government="naics"` to keep
    them in their NAICS sector instead.
  * International government (own 4) is dropped.
  * NOT done (needs non-QCEW data): CES benchmark adds employment that UI does not
    cover, e.g. railroads (RRB), religious organizations, some student workers. Add
    those separately if you need levels that match CES benchmarks exactly.

Size class:
  * Assigned once per year from March employment (Q1, month 3), as QCEW does, and held
    fixed for every month of that year.
  * `size_unit="establishment"` sizes each worksite (QCEW convention).
    `size_unit="uiacct"` sizes the whole UI account, i.e. sums March employment over all
    the account's establishments (in or out of scope), which matches how the CES sample
    frame is built from UI accounts.
  * Units with no Q1 record that year (births after March) are sized from their first
    month with nonzero employment that year. Set
    `fallback=False` to leave them unsized (size_class null) as published QCEW does.
  * Default bins are the 9 QCEW size classes. Pass your own `bins` to collapse them
    (e.g. to CES sampling strata).

Run:
  uv run python src/qcew_ces.py INPUT.parquet OUT.parquet [--by-state] [--size-unit uiacct]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class Cols:
    """Column names in your QCEW establishment file."""

    state: str = "state_fips"
    uiacct: str = "uiacct"
    rptunit: str = "rptunit"  # establishment within UI account
    year: str = "year"
    qtr: str = "qtr"
    own: str = "own_code"
    naics: str = "naics"
    m1: str = "month1_emplvl"
    m2: str = "month2_emplvl"
    m3: str = "month3_emplvl"


# QCEW size classes: lower bound of each class (employees in March).
QCEW_BINS: list[tuple[int, str]] = [
    (0, "1: <5"),
    (5, "2: 5-9"),
    (10, "3: 10-19"),
    (20, "4: 20-49"),
    (50, "5: 50-99"),
    (100, "6: 100-249"),
    (250, "7: 250-499"),
    (500, "8: 500-999"),
    (1000, "9: 1000+"),
]

GOV_SECTORS = {1: "91", 2: "92", 3: "93"}  # federal, state, local
SECTOR_GROUPS = {"31": "31-33", "32": "31-33", "33": "31-33",
                 "44": "44-45", "45": "44-45",
                 "48": "48-49", "49": "48-49"}


def read_any(path: str | Path) -> pl.LazyFrame:
    p = str(path)
    if p.endswith(".parquet"):
        return pl.scan_parquet(p)
    if p.endswith(".csv"):
        return pl.scan_csv(p, infer_schema_length=0)  # all strings; cast below
    raise ValueError(f"unsupported file type: {p}")


def _standardize(lf: pl.LazyFrame, c: Cols) -> pl.LazyFrame:
    return lf.with_columns(
        pl.col(c.state).cast(pl.String).str.zfill(2),
        pl.col(c.uiacct).cast(pl.String),
        pl.col(c.rptunit).cast(pl.String),
        pl.col(c.year).cast(pl.Int32),
        pl.col(c.qtr).cast(pl.Int8),
        pl.col(c.own).cast(pl.Int8),
        pl.col(c.naics).cast(pl.String).str.strip_chars(),
        *[pl.col(m).cast(pl.Float64).fill_null(0) for m in (c.m1, c.m2, c.m3)],
    )


def _monthly(lf: pl.LazyFrame, c: Cols) -> pl.LazyFrame:
    """Quarterly rows -> one row per establishment-month."""
    keep = [c.state, c.uiacct, c.rptunit, c.year, c.qtr, c.own, c.naics]
    return (
        lf.select(*keep, pl.col(c.m1).alias("1"), pl.col(c.m2).alias("2"), pl.col(c.m3).alias("3"))
        .unpivot(index=keep, variable_name="mq", value_name="emp")
        .with_columns(
            ((pl.col(c.qtr).cast(pl.Int8) - 1) * 3 + pl.col("mq").cast(pl.Int8)).alias("month")
        )
        .drop("mq")
    )


def _size_basis(monthly: pl.LazyFrame, c: Cols, unit_keys: list[str], fallback: bool) -> pl.LazyFrame:
    """March employment per sizing unit per year, with optional first-month fallback."""
    est = [c.state, c.uiacct, c.rptunit]
    # Collapse to one value per establishment-month first (guards against duplicate rows).
    per_est = monthly.group_by(*est, c.year, "month").agg(pl.col("emp").sum())
    march = (
        per_est.filter(pl.col("month") == 3)
        .group_by(*unit_keys, c.year)
        .agg(pl.col("emp").sum().alias("size_emp"))
        .with_columns(pl.lit("march").alias("size_source"))
    )
    if not fallback:
        return march
    # Unit's employment in its first month with any employment that year (0 if none).
    first = (
        per_est.group_by(*unit_keys, c.year, "month")
        .agg(pl.col("emp").sum())
        .group_by(*unit_keys, c.year)
        .agg(pl.col("emp").filter(pl.col("emp") > 0).sort_by(pl.col("month").filter(pl.col("emp") > 0))
             .first().fill_null(0).alias("size_emp"))
        .with_columns(pl.lit("first_month").alias("size_source"))
    )
    return pl.concat([march, first.join(march, on=[*unit_keys, c.year], how="anti")])


def _size_class(expr: pl.Expr, bins: list[tuple[int, str]]) -> pl.Expr:
    out = pl.lit(None, dtype=pl.String)
    for lo, label in bins:  # ascending: later (larger) bins overwrite
        out = pl.when(expr >= lo).then(pl.lit(label)).otherwise(out)
    return out


def _ces_scope(lf: pl.LazyFrame, c: Cols, government: str) -> pl.LazyFrame:
    n = pl.col(c.naics)
    private = pl.col(c.own) == 5
    gov = pl.col(c.own).is_in(list(GOV_SECTORS))
    keep = (
        (private & ~(n.str.starts_with("11") & ~n.str.starts_with("1133")) & ~n.str.starts_with("814"))
        | gov
    )
    sector2 = n.str.slice(0, 2)
    naics_sector = sector2.replace(SECTOR_GROUPS)
    if government == "ces":
        sector = (
            pl.when(gov)
            .then(pl.col(c.own).replace_strict(GOV_SECTORS, default=None, return_dtype=pl.String))
            .otherwise(naics_sector)
        )
    elif government == "naics":
        sector = naics_sector
    else:
        raise ValueError("government must be 'ces' or 'naics'")
    return lf.filter(keep).with_columns(sector.alias("sector"))


def qcew_ces_sector_size(
    lf: pl.LazyFrame,
    cols: Cols = Cols(),
    *,
    by_state: bool = False,
    size_unit: str = "establishment",
    bins: list[tuple[int, str]] = QCEW_BINS,
    fallback: bool = True,
    government: str = "ces",
) -> pl.LazyFrame:
    """Monthly CES-equivalent QCEW employment by 2-digit sector x size class.

    Returns one row per [state_fips,] year, month, sector, size_class with
    `employment` and `n_units` (establishment records that month, zeros included).
    size_class is null only when `fallback=False` and the unit had no Q1 record.
    """
    c = cols
    if size_unit == "establishment":
        unit_keys = [c.state, c.uiacct, c.rptunit]
    elif size_unit == "uiacct":
        unit_keys = [c.state, c.uiacct]
    else:
        raise ValueError("size_unit must be 'establishment' or 'uiacct'")

    std = _standardize(lf, c)
    monthly = _monthly(std, c)

    # Size from ALL records (before scope filter), so an account's size reflects
    # its whole workforce even if part of it is out of CES scope.
    sizes = _size_basis(monthly, c, unit_keys, fallback).with_columns(
        _size_class(pl.col("size_emp"), bins).alias("size_class")
    )

    group = ([c.state] if by_state else []) + [c.year, "month", "sector", "size_class"]
    return (
        _ces_scope(monthly, c, government)
        .join(sizes.select(*unit_keys, c.year, "size_class"), on=[*unit_keys, c.year], how="left")
        .group_by(group)
        .agg(
            pl.col("emp").sum().alias("employment"),
            pl.len().alias("n_units"),
        )
        .sort(group, nulls_last=True)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="QCEW establishment file (.parquet or .csv)")
    ap.add_argument("output", help="output .parquet or .csv")
    ap.add_argument("--by-state", action="store_true")
    ap.add_argument("--size-unit", choices=["establishment", "uiacct"], default="establishment")
    ap.add_argument("--no-fallback", action="store_true", help="leave non-Q1 units unsized")
    ap.add_argument("--government", choices=["ces", "naics"], default="ces")
    a = ap.parse_args()

    out = qcew_ces_sector_size(
        read_any(a.input),
        by_state=a.by_state,
        size_unit=a.size_unit,
        fallback=not a.no_fallback,
        government=a.government,
    ).collect()
    if a.output.endswith(".csv"):
        out.write_csv(a.output)
    else:
        out.write_parquet(a.output)
    print(out)


if __name__ == "__main__":
    main()

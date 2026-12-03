"""Aggregate monthly QCEW microdata to 2-digit NAICS sector x size class (CES-equivalent scope).

Input: one row per establishment per month with year, month, NAICS (6-digit), employment,
own_code, plus an establishment ID if you have one.

Size class:
  * With `id_col`: each establishment is sized by its March employment and keeps that
    class all year (QCEW convention). Establishments with no March record are sized from
    their first month with nonzero employment that year.
  * Without `id_col`: each row is sized by its own employment that month, so an
    establishment can change class from month to month.

Requires: Python 3.9+ and polars 1.0+ (pip install polars). No other dependencies.

Run: python qcew_sector_size.py INPUT.parquet OUT.parquet [--id-col estab_id]
"""

from __future__ import annotations

import argparse

import polars as pl

# QCEW size classes: (lower bound of March employment, label). Edit to collapse classes.
SIZE_BINS = [
    (0, "1: 0-4"), (5, "2: 5-9"), (10, "3: 10-19"), (20, "4: 20-49"),
    (50, "5: 50-99"), (100, "6: 100-249"), (250, "7: 250-499"),
    (500, "8: 500-999"), (1000, "9: 1000+"),
]

# 2-digit sectors that CES publishes combined.
SECTOR_GROUPS = {"31": "31-33", "32": "31-33", "33": "31-33",
                 "44": "44-45", "45": "44-45", "48": "48-49", "49": "48-49"}
GOV_SECTORS = {1: "91", 2: "92", 3: "93"}  # federal, state, local government


def size_class(expr: pl.Expr, bins=SIZE_BINS) -> pl.Expr:
    out = pl.lit(None, dtype=pl.String)
    for lo, label in bins:  # ascending, so larger bins overwrite smaller
        out = pl.when(expr >= lo).then(pl.lit(label)).otherwise(out)
    return out


def sector_size_aggregate(
    lf: pl.LazyFrame,
    *,
    naics_col: str = "NAICS",
    emp_col: str = "employment",
    own_col: str = "own_code",
    id_col: str | None = None,
    extra_by: list[str] = (),  # e.g. ["state"]
    bins=SIZE_BINS,
) -> pl.LazyFrame:
    lf = lf.with_columns(
        pl.col("year").cast(pl.Int32),
        pl.col("month").cast(pl.Int8),
        pl.col(naics_col).cast(pl.String).str.strip_chars().alias("naics"),
        pl.col(own_col).cast(pl.Int8).alias("own"),
        pl.col(emp_col).cast(pl.Float64).fill_null(0).alias("emp"),
    )

    # --- size class -------------------------------------------------------------
    if id_col:
        keys = [id_col, "year"]
        march = (lf.filter(pl.col("month") == 3)
                 .group_by(keys).agg(pl.col("emp").sum().alias("size_emp")))
        first_pos = (lf.filter(pl.col("emp") > 0)
                     .group_by(keys).agg(pl.col("emp").sort_by("month").first().alias("size_emp")))
        sizes = pl.concat([march, first_pos.join(march, on=keys, how="anti")])
        lf = (lf.join(sizes, on=keys, how="left")
                .with_columns(pl.col("size_emp").fill_null(0)))
    else:
        lf = lf.with_columns(pl.col("emp").alias("size_emp"))
    lf = lf.with_columns(size_class(pl.col("size_emp"), bins).alias("size_class"))

    # --- CES-equivalent scope + 2-digit sector ----------------------------------
    n = pl.col("naics")
    private = pl.col("own") == 5
    gov = pl.col("own").is_in(list(GOV_SECTORS))
    in_scope = (
        private
        & ~(n.str.starts_with("11") & ~n.str.starts_with("1133"))  # ag out, logging in
        & ~n.str.starts_with("814")                                  # private households out
    ) | gov
    sector = (
        pl.when(gov)
        .then(pl.col("own").replace_strict(GOV_SECTORS, default=None, return_dtype=pl.String))
        .otherwise(n.str.slice(0, 2).replace(SECTOR_GROUPS))
    )

    by = [*extra_by, "year", "month", "sector", "size_class"]
    return (
        lf.filter(in_scope)
        .with_columns(sector.alias("sector"))
        .group_by(by)
        .agg(pl.col("emp").sum().alias("employment"), pl.len().alias("n_records"))
        .sort(by)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--id-col", default=None, help="establishment ID column, for March-based sizing")
    ap.add_argument("--by", nargs="*", default=[], help="extra grouping columns, e.g. state")
    a = ap.parse_args()

    lf = pl.scan_parquet(a.input) if a.input.endswith(".parquet") else pl.scan_csv(a.input)
    bad = (lf.select(pl.col("NAICS").cast(pl.String).str.strip_chars().alias("n"))
             .filter(pl.col("n").str.len_chars() != 6).select(pl.len()).collect().item())
    if bad:
        print(f"warning: {bad:,} records have a NAICS code that is not 6 digits")
    out = sector_size_aggregate(lf, id_col=a.id_col, extra_by=a.by).collect()
    out.write_parquet(a.output) if a.output.endswith(".parquet") else out.write_csv(a.output)
    print(out)


if __name__ == "__main__":
    main()

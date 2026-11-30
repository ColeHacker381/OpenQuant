import argparse

from pathlib import Path
from time import perf_counter

from openquant.market.ingestion import ingest_file


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Import downloaded Databento NQ "
            "OHLCV-1s CSV files into Parquet"
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250_000
    )

    args = parser.parse_args()

    if args.input.is_file():
        files = [args.input]

    elif args.input.is_dir():
        files = sorted(
            path
            for path in args.input.rglob("*")
            if path.is_file()
            and path.name.endswith(
                (
                    ".ohlcv-1s.csv",
                    ".ohlcv-1s.csv.zst"
                )
            )
        )

    else:
        parser.error("Input path does not exist")

    if not files:
        parser.error("No OHLCV-1s CSV files found")

    if args.chunk_size <= 0:
        parser.error("Chunk size must be positive")

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    total_read = 0
    total_written = 0

    started = perf_counter()

    print("OPENQUANT DATABENTO IMPORT")
    print("=" * 72)
    print(f"Files: {len(files):,}")

    for index, source in enumerate(files, start=1):
        name = source.name

        if name.endswith(".zst"):
            name = name[:-4]

        destination = args.output / (
            Path(name).stem + ".parquet"
        )

        print(
            f"\n[{index}/{len(files)}] {source.name}",
            flush=True
        )

        if destination.exists():
            raise FileExistsError(
                f"Already imported: {destination}"
            )

        rows_read, rows_written = ingest_file(
            source,
            destination,
            chunk_size=args.chunk_size
        )

        total_read += rows_read
        total_written += rows_written

        print(f"Rows read:     {rows_read:,}")
        print(f"Rows retained: {rows_written:,}")
        print(f"Rows excluded: {rows_read - rows_written:,}")

    elapsed = perf_counter() - started

    print("\n" + "=" * 72)
    print("IMPORT COMPLETE")

    print(f"Total input rows:  {total_read:,}")
    print(f"Total output rows: {total_written:,}")
    print(f"Runtime: {elapsed:.3f} s")
    print(f"Throughput: {total_read / elapsed:,.0f} rows/s")


if __name__ == "__main__":
    main()
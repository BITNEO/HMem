"""Run the H-Mem AdaptiveReserve experiment or an offline smoke test."""

import argparse
import os
from pathlib import Path

from hmem_eval import METHOD


DEFAULT_BUDGET = {"locomo": 576, "longmemeval": 140}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--offline",
        action="store_true",
        help="Run the controller on local synthetic memories",
    )
    mode.add_argument(
        "--dataset", choices=tuple(DEFAULT_BUDGET), help="Benchmark to run"
    )
    parser.add_argument("--data", type=Path, help="Path to the original benchmark JSON")
    parser.add_argument(
        "--budget", type=int, help="Maximum retained records per conversation"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Root for generated benchmark files",
    )
    args = parser.parse_args()

    if args.budget is not None and args.budget < 1:
        parser.error("--budget must be positive")
    if args.offline:
        if args.data is not None:
            parser.error("--offline uses a built-in synthetic memory bank")
        from hmem_eval.smoke_test import run_smoke

        run_smoke(args.budget if args.budget is not None else 3)
        return

    if args.data is None or not args.data.is_file():
        parser.error("--dataset requires --data pointing to an existing JSON file")
    if not os.environ.get("DASHSCOPE_API_KEY", "").strip():
        parser.error("Set DASHSCOPE_API_KEY in your environment for benchmark runs")

    from hmem_eval import prepare_mem0, run_benchmark

    budget = args.budget if args.budget is not None else DEFAULT_BUDGET[args.dataset]
    root = args.output / args.dataset
    data = args.data.resolve()
    if args.dataset == "longmemeval":
        from hmem_eval.prepare_longmemeval import convert, load_any, write_json

        converted = root / "fixedhost.json"
        if not converted.is_file() or converted.stat().st_mtime < data.stat().st_mtime:
            write_json(converted, convert(load_any(data)))
        data = converted

    source = root / "source"
    output = root / f"hmem-b{budget}"
    prepare_mem0.main(
        [
            "--stage",
            "ingest-retrieve",
            "--data",
            str(data),
            "--output",
            str(source),
            "--no-hf-local-files-only",
        ]
    )
    run_benchmark.main(
        [
            "--stage",
            "all",
            "--data",
            str(data),
            "--source-output",
            str(source),
            "--output",
            str(output),
            "--memory-budget",
            str(budget),
            "--methods",
            METHOD,
            "--no-hf-local-files-only",
        ]
    )
    print(output / "summary" / "paper_ready_rows.csv")


if __name__ == "__main__":
    main()

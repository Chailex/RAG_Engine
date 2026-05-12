from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config.settings import BENCHMARK_QUERIES, CORPUS
from src.modules.retrieval.retrieval_engine import RetrievalEngine
from src.utils.helpers import (
    print_comparison_table,
    results_to_dict,
    save_json_report,
)


def run_benchmark():
    engine = RetrievalEngine()
    engine.ingest(CORPUS)

    report = []

    for query in BENCHMARK_QUERIES:
        print(f"\n[main] Processing query: '{query}'")

        results_a = engine.retrieve_raw(query)
        results_b, expanded = engine.retrieve_expanded(query)
        print(f"       Expanded query   : '{expanded[:120]}…'")

        report.append(results_to_dict(query, results_a, results_b))

    return report


def main():
    report = run_benchmark()

    print("\n\n" + "=" * 80)
    print("  STRATEGY A vs STRATEGY B – COMPARISON REPORT")
    print("=" * 80)
    print_comparison_table(report)

    output_path = os.path.join(os.path.dirname(__file__), "..", "benchmark_report.json")
    save_json_report(report, os.path.normpath(output_path))


if __name__ == "__main__":
    main()

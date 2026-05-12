from __future__ import annotations

import json
import textwrap
from typing import Any


def truncate(text, max_chars = 120):
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"


def format_result_row(rank, score, chunk):
    short = truncate(chunk, 110)
    return f"  [{rank}] score={score:.4f} | {short}"


def results_to_dict(
    query,
    strategy_a,
    strategy_b,
):
    def _fmt(results):
        return [
            {"rank": i + 1, "score": round(float(s), 6), "chunk": c}
            for i, (s, c) in enumerate(results)
        ]

    return {
        "query": query,
        "strategy_a_raw_vector_search": _fmt(strategy_a),
        "strategy_b_ai_enhanced_retrieval": _fmt(strategy_b),
    }


def print_comparison_table(report):
    separator = "=" * 80
    for entry in report:
        print(separator)
        print(f"QUERY: {entry['query']}")
        print()
        print("  Strategy A – Raw Vector Search")
        for r in entry["strategy_a_raw_vector_search"]:
            print(f"    [{r['rank']}] score={r['score']:.4f} | {truncate(r['chunk'], 100)}")
        print()
        print("  Strategy B – AI-Enhanced Retrieval (Query Expansion)")
        for r in entry["strategy_b_ai_enhanced_retrieval"]:
            print(f"    [{r['rank']}] score={r['score']:.4f} | {truncate(r['chunk'], 100)}")
        print()
    print(separator)


def save_json_report(report, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"[helpers] JSON report saved → {path}")

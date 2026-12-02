"""Plain-text cost table."""

from __future__ import annotations

from .benchmark import CallRecord, Summary

HEADER = (
    f"{'#':>2} {'rnd':>3} {'Q':>2} {'source':<15} {'new_in':>7} {'c_write':>7} {'c_read':>7} "
    f"{'out':>6} {'cost$':>9} {'no-cache$':>9} {'sec':>5}"
)
RULE = "-" * len(HEADER)


def source_label(record: CallRecord) -> str:
    r = record.result
    if r.from_response_cache:
        return "response-cache"
    if r.cache_read:
        return "model+cache-hit"
    if r.cache_write:
        return "model+cache-wr"
    return "model"


def format_row(record: CallRecord) -> str:
    r = record.result
    return (
        f"{record.index:>2} {record.round:>3} {record.question_no:>2} {source_label(record):<15} "
        f"{r.uncached_input:>7} {r.cache_write:>7} {r.cache_read:>7} {r.output:>6} "
        f"{record.cost:>9.5f} {record.cost_without_cache:>9.5f} {record.seconds:>5.1f}"
    )


def format_footer(summary: Summary) -> str:
    recs = summary.records
    new_in = sum(r.result.uncached_input for r in recs)
    write = sum(r.result.cache_write for r in recs)
    read = sum(r.result.cache_read for r in recs)
    out = sum(r.result.output for r in recs)
    return "\n".join(
        [
            RULE,
            f"{'TOTAL':<25} {new_in:>7} {write:>7} {read:>7} {out:>6} "
            f"{summary.cost:>9.5f} {summary.cost_without_cache:>9.5f}",
            "",
            f"Total cost: ${summary.cost:.5f}   without any caching: "
            f"${summary.cost_without_cache:.5f}   saved: {summary.savings_pct:.1f}%",
            f"Prompt-cache hits: {read} input tokens read from the provider cache.",
        ]
    )

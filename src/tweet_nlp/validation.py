"""Data quality checks on the raw TweetEval splits with Great Expectations.

Run before training (fail fast) and in CI:
    tweet-nlp-validate

Every split is validated against the same expectations; only the expected row count changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import great_expectations as gx
import pandas as pd
from great_expectations.data_context.types.base import ProgressBarsConfig

from tweet_nlp.data import DEFAULT_DATA_DIR, SPLITS, load_split

TASK = "emotion"
LABELS = [0, 1, 2, 3]
COLUMNS = ["text", "label"]
MAX_TEXT_LENGTH = 300  # observed max is 160 characters; tweets are at most 280 + HTML escapes

# Observed sizes: train 3257, validation 374, test 1421. Ranges catch truncated or wrong downloads.
ROW_COUNT_RANGES: dict[str, tuple[int, int]] = {
    "train": (3000, 3500),
    "validation": (300, 450),
    "test": (1300, 1550),
}


def build_suite(split: str, row_count_range: tuple[int, int] | None = None) -> gx.ExpectationSuite:
    """Expectations for one raw split. Requires an active GX context.

    `row_count_range` is `(min_rows, max_rows)`; when `None` the row count is not checked
    (e.g. in tests or for subsampled smoke-test data).
    """
    expectations: list[gx.expectations.Expectation] = []

    if row_count_range is not None:
        min_rows, max_rows = row_count_range
        expectations.append(gx.expectations.ExpectTableRowCountToBeBetween(min_value=min_rows, max_value=max_rows))

    expectations += [
        gx.expectations.ExpectTableColumnsToMatchOrderedList(column_list=COLUMNS),
        gx.expectations.ExpectColumnTypeToBe(column="text", type_="str"),
        gx.expectations.ExpectColumnTypeToBe(column="label", type_="int"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="text"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="label"),
        gx.expectations.ExpectColumnDistinctValuesToBeInSet(column="label", value_set=LABELS),
        gx.expectations.ExpectColumnValueLengthsToBeBetween(column="text", min_value=1, max_value=MAX_TEXT_LENGTH),
    ]
    suite = gx.ExpectationSuite(name=f"{TASK}_{split}_raw")
    for expectation in expectations:
        suite.add_expectation(expectation)
    return suite


def validate_split(
    df: pd.DataFrame, split: str, row_count_range: tuple[int, int] | None = None
) -> tuple[bool, list[str]]:
    """Validate one raw split.

    Returns `(success, failures)`, where each failure is a short human-readable description.
    A fresh ephemeral context is used on every call, so calls are independent.
    """
    context = gx.get_context(mode="ephemeral")
    context.variables.progress_bars = ProgressBarsConfig(globally=False)

    batch = (
        context.data_sources.add_pandas("pandas")
        .add_dataframe_asset(name=split)
        .add_batch_definition_whole_dataframe("whole_dataframe")
        .get_batch(batch_parameters={"dataframe": df})
    )
    result = batch.validate(build_suite(split, row_count_range))

    failures = []
    for r in result.results:
        if r.success:
            continue
        cfg = r.expectation_config
        column = cfg.kwargs.get("column")
        target = f" on '{column}'" if column else ""
        # Column-value expectations report the offending values; table-level ones an observed value.
        unexpected = r.result.get("partial_unexpected_list")
        if unexpected:
            detail = "unexpected: " + ", ".join(repr(v.item() if hasattr(v, "item") else v) for v in unexpected)
        else:
            detail = f"observed: {r.result.get('observed_value')}"
        failures.append(f"{cfg.type}{target} ({detail})")
    return result.success, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the raw TweetEval splits.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    all_ok = True
    for split in SPLITS:
        ok, failures = validate_split(load_split(TASK, split, args.data_dir), split, ROW_COUNT_RANGES.get(split))
        all_ok &= ok
        print(f"[{TASK}] {split:<10} {'passed' if ok else 'FAILED'}")
        for failure in failures:
            print(f"    - {failure}")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

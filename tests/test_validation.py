import pandas as pd

from tweet_nlp.validation import MAX_TEXT_LENGTH, validate_split


def _valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": ["hello world", "this is a test", "another tweet"],
            "label": [0, 1, 2],
        }
    )


def test_valid_dataframe_passes():
    df = _valid_df()
    success, failures = validate_split(df, "pytest")
    assert success
    assert not failures


def test_invalid_row_count():
    df = _valid_df()
    success, failures = validate_split(df, "pytest", (10, 20))
    assert not success
    assert any("expect_table_row_count_to_be_between" in f for f in failures)


def test_valid_row_count():
    df = _valid_df()
    success, failures = validate_split(df, "pytest", (1, 3))
    assert success
    assert not failures


def test_invalid_text_column():
    df = pd.DataFrame({"value": ["hello world", "this is a test", "another tweet"], "label": [0, 1, 2]})
    success, failures = validate_split(df, "pytest")
    assert not success
    assert any("expect_table_columns_to_match_ordered_list" in f for f in failures)


def test_invalid_label_column():
    df = pd.DataFrame({"text": ["hello world", "this is a test", "another tweet"], "class": [0, 1, 2]})
    success, failures = validate_split(df, "pytest")
    assert not success
    assert any("expect_table_columns_to_match_ordered_list" in f for f in failures)


def test_none_text_value():
    df = pd.DataFrame({"text": [None, "this is a test", "another tweet"], "label": [0, 1, 2]})
    success, failures = validate_split(df, "pytest")
    assert not success
    assert any("expect_column_values_to_not_be_null" in f for f in failures)


def test_none_label_value():
    df = pd.DataFrame({"text": ["hello world", "this is a test", "another tweet"], "label": [None, 1, 0]})
    success, failures = validate_split(df, "pytest")
    assert not success
    assert any("expect_column_values_to_not_be_null" in f for f in failures)


def test_wrong_label_value():
    df = pd.DataFrame({"text": ["hello world", "this is a test", "another tweet"], "label": [9, 1, 0]})
    success, failures = validate_split(df, "pytest")
    assert not success
    assert any("expect_column_distinct_values_to_be_in_set" in f for f in failures)


def test_zero_text_length():
    df = pd.DataFrame({"text": ["", "this is a test", "another tweet"], "label": [0, 1, 2]})
    success, failures = validate_split(df, "pytest")
    assert not success
    assert any("expect_column_value_lengths_to_be_between" in f for f in failures)


def test_too_long_text_length():
    df = pd.DataFrame({"text": ["a" * (MAX_TEXT_LENGTH + 1), "this is a test", "another tweet"], "label": [0, 1, 2]})
    success, failures = validate_split(df, "pytest")
    assert not success
    assert any("expect_column_value_lengths_to_be_between" in f for f in failures)

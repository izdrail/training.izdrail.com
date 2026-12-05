from hf_trainer.datasets import (
    Example, format_example, load_examples, train_val_split, validate_dataset,
)


def alpaca(i=1):
    return {"instruction": f"Question {i}?", "input": "", "output": f"Answer {i}."}


def test_valid_alpaca_dataset(jsonl_file):
    path = jsonl_file([alpaca(1), alpaca(2), alpaca(3)])
    report = validate_dataset(path)
    assert report.ok
    assert report.schema == "alpaca"
    assert report.examples == 3
    assert report.estimated_tokens > 0


def test_chat_schema_detected(jsonl_file):
    rows = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]} for _ in range(3)]
    report = validate_dataset(jsonl_file(rows))
    assert report.ok and report.schema == "chat"


def test_prompt_completion_detected(jsonl_file):
    rows = [{"prompt": "2+2=", "completion": "4"}, {"prompt": "3+3=", "completion": "6"}]
    report = validate_dataset(jsonl_file(rows))
    assert report.ok and report.schema == "prompt_completion"


def test_missing_file_errors(tmp_path):
    report = validate_dataset(str(tmp_path / "nope.jsonl"))
    assert not report.ok
    assert any("not found" in e for e in report.errors)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_text("x")
    report = validate_dataset(str(path))
    assert not report.ok
    assert any("unsupported file type" in e for e in report.errors)


def test_invalid_json_lines_reported(jsonl_file):
    path = jsonl_file(['{"instruction": "a", "output": "b"}', "{bad json", alpaca(3)])
    report = validate_dataset(path)
    assert not report.ok
    assert any("invalid JSON" in e for e in report.errors)


def test_unrecognised_shape(jsonl_file):
    path = jsonl_file([{"foo": "bar"}, {"foo": "baz"}])
    report = validate_dataset(path)
    assert not report.ok
    assert any("unrecognised shape" in e for e in report.errors)


def test_too_few_examples(jsonl_file):
    report = validate_dataset(jsonl_file([alpaca(1)]))
    assert not report.ok
    assert any("at least" in e for e in report.errors)


def test_duplicates_warn(jsonl_file):
    rows = [alpaca(1)] * 4
    report = validate_dataset(jsonl_file(rows))
    assert report.ok
    assert report.duplicate_count == 3
    assert any("duplicate" in w for w in report.warnings)


def test_mixed_schemas_warn(jsonl_file):
    rows = [alpaca(1), alpaca(2), {"prompt": "p", "completion": "c"}]
    report = validate_dataset(jsonl_file(rows))
    assert report.schema == "mixed"
    assert any("mixed" in w for w in report.warnings)


def test_format_alpaca_with_and_without_input():
    with_input = format_example(Example("alpaca", {"instruction": "i", "input": "in", "output": "o"}))
    assert "### Input:" in with_input
    without = format_example(Example("alpaca", {"instruction": "i", "input": "", "output": "o"}))
    assert "### Input:" not in without and "### Response:" in without


def test_format_chat():
    text = format_example(Example("chat", {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}))
    assert "### User:" in text and "### Assistant:" in text


def test_train_val_split_small_dataset_keeps_all(jsonl_file):
    path = jsonl_file([alpaca(i) for i in range(5)])
    examples = load_examples(path)
    train, val = train_val_split(examples)
    assert len(train) == 5 and val == []


def test_train_val_split_large_dataset(jsonl_file):
    path = jsonl_file([alpaca(i) for i in range(40)])
    examples = load_examples(path)
    train, val = train_val_split(examples, val_fraction=0.25)
    assert len(val) == 10 and len(train) == 30

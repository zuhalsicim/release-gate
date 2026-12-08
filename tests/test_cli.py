# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""Command-line gate (`python -m release_gate.cli`) on the real benchmark and standalone JSON/JSONL files."""

import json
import re
import shlex
from pathlib import Path

import pytest

from release_gate import cli
from release_gate.data import DataError

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_data_dir_modes_match_published_decisions(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.run(["--data-dir", str(DATA), "--candidate", "q8_0"]) == 0
    q8 = capsys.readouterr().out
    assert "## Release gate: **ship** (`q8_0` vs `f16`)" in q8
    assert "Additional decision: non-inferior." in q8
    assert "Not a regulatory non-inferiority claim." in q8

    assert cli.run(["--data-dir", str(DATA), "--candidate", "q5_k_m"]) == 2
    q5 = capsys.readouterr().out
    assert "## Release gate: **cannot tell** (`q5_k_m` vs `f16`)" in q5
    assert "Additional decision: non-inferior." in q5

    assert cli.run(["--data-dir", str(DATA), "--candidate", "q5_k_m", "--allow-cannot-tell"]) == 0
    capsys.readouterr()

    assert cli.run(["--data-dir", str(DATA), "--candidate", "q4_k_m"]) == 1
    q4 = capsys.readouterr().out
    assert "## Release gate: **hold** (`q4_k_m` vs `f16`)" in q4
    assert "Additional decision: inferior." in q4


def test_standalone_json_files_with_optional_speed_and_memory_and_json_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = _write_json(
        tmp_path / "base.json",
        {
            "questions": 400,
            "correct": 400,
            "tokens_per_second": 10.0,
            "per_question": [{"index": i, "correct": True} for i in range(400)],
        },
    )
    cand = _write_json(
        tmp_path / "cand.json",
        {
            "questions": 400,
            "correct": 400,
            "tokens_per_second": 15.0,
            "peak_memory_bytes": 1_500_000_000,
            "per_question": [{"index": i, "correct": True} for i in range(400)],
        },
    )
    code = cli.run(
        [
            "--baseline-file",
            str(base),
            "--candidate-file",
            str(cand),
            "--baseline-name",
            "v1",
            "--candidate-name",
            "v2",
            "--format",
            "json",
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["baseline"], report["candidate"], report["decision"]) == ("v1", "v2", "ship")
    assert report["non_inferiority"] == "inconclusive"
    assert "loss_ci_high_points" in report
    assert [c["name"] for c in report["checks"]] == ["accuracy", "speed", "memory"]


def test_jsonl_input_and_github_actions_summary_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = tmp_path / "f16.jsonl"
    cand = tmp_path / "q4.jsonl"
    base.write_text("\n".join([*(json.dumps({"index": i, "correct": True}) for i in range(20)), ""]), encoding="utf-8")
    cand.write_text(
        "\n\n".join(json.dumps({"index": i, "correct": i >= 10}) for i in range(20)),
        encoding="utf-8",
    )
    summary = tmp_path / "summary.md"
    gh_out = tmp_path / "output.txt"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))

    code = cli.run(["--baseline-file", str(base), "--candidate-file", str(cand)])
    assert code == 1
    capsys.readouterr()
    assert "## Release gate: **hold**" in summary.read_text(encoding="utf-8")
    out_lines = dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines())
    assert out_lines["decision"] == "hold"
    assert out_lines["non_inferiority"] == "inferior"
    assert (out_lines["lost"], out_lines["gained"]) == ("10", "0")
    assert "loss_ci_high_points" in out_lines
    assert "Not a regulatory non-inferiority claim." in summary.read_text(encoding="utf-8")


def test_zero_differing_questions_renders_none_for_detectable_loss(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = _write_json(tmp_path / "a.json", {"per_question": [{"index": i, "correct": True} for i in range(200)]})
    cand = _write_json(tmp_path / "b.json", {"per_question": [{"index": i, "correct": True} for i in range(200)]})
    assert cli.run(["--baseline-file", str(base), "--candidate-file", str(cand)]) == 2
    assert "| Smallest detectable net loss | none |" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "pass --candidate"),
        (["--baseline-file", "a.json"], "pass both --baseline-file and --candidate-file"),
        (
            ["--baseline-file", "a.json", "--candidate-file", "b.json", "--candidate", "q8_0"],
            "not both",
        ),
        (["--data-dir", str(DATA), "--baseline", "nope", "--candidate", "q8_0"], "unknown baseline variant"),
        (["--data-dir", str(DATA), "--candidate", "nope"], "unknown candidate variant"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--max-accuracy-loss-points", "-1"], "between 0 and 100"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--max-accuracy-loss-points", "101"], "between 0 and 100"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--max-accuracy-loss-points", "nan"], "between 0 and 100"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--max-accuracy-loss-points", "inf"], "between 0 and 100"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--min-speedup", "0"], "min-speedup"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--min-speedup", "nan"], "min-speedup"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--max-peak-memory-gb", "0"], "max-peak-memory-gb"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--max-peak-memory-gb", "inf"], "max-peak-memory-gb"),
        (["--data-dir", str(DATA), "--candidate", "q8_0", "--significance-level", "1"], "strictly between 0 and 1"),
    ],
)
def test_invalid_cli_arguments_report_to_stderr_and_exit_1(
    args: list[str],
    expected: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.run(args) == 1
    assert expected in capsys.readouterr().err


def test_malformed_result_files_raise_clear_errors(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(DataError, match="missing result file"):
        cli.load_result_file(missing)

    empty = tmp_path / "empty.json"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(DataError, match="is empty"):
        cli.load_result_file(empty)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(DataError, match="not valid JSON"):
        cli.load_result_file(bad_json)

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"index": 0, "correct": true}\nnot-json\n', encoding="utf-8")
    with pytest.raises(DataError, match=r"bad\.jsonl:2 is not valid JSON"):
        cli.load_result_file(bad_jsonl)

    no_list = _write_json(tmp_path / "nolist.json", {"per_question": "nope"})
    with pytest.raises(DataError, match="per_question"):
        cli.load_result_file(no_list)

    empty_rows = _write_json(tmp_path / "empty_rows.json", {"per_question": []})
    with pytest.raises(DataError, match="no entries"):
        cli.load_result_file(empty_rows)

    not_obj = _write_json(tmp_path / "not_obj.json", {"per_question": [1]})
    with pytest.raises(DataError, match="JSON object"):
        cli.load_result_file(not_obj)

    missing_field = _write_json(tmp_path / "missing_f.json", {"per_question": [{"index": 0}]})
    with pytest.raises(DataError, match="needs 'index' and 'correct'"):
        cli.load_result_file(missing_field)

    bool_index = _write_json(tmp_path / "bool_idx.json", {"per_question": [{"index": True, "correct": True}]})
    with pytest.raises(DataError, match="'index' must be an integer"):
        cli.load_result_file(bool_index)

    bad_correct = _write_json(tmp_path / "bad_c.json", {"per_question": [{"index": 0, "correct": 1}]})
    with pytest.raises(DataError, match="'correct' must be true or false"):
        cli.load_result_file(bad_correct)

    dup = _write_json(
        tmp_path / "dup.json",
        {"per_question": [{"index": 0, "correct": True}, {"index": 0, "correct": False}]},
    )
    with pytest.raises(DataError, match="duplicate question index 0"):
        cli.load_result_file(dup)

    bad_totals_type = _write_json(
        tmp_path / "bad_tot_type.json",
        {"questions": True, "correct": 1, "per_question": [{"index": 0, "correct": True}]},
    )
    with pytest.raises(DataError, match="'questions' and 'correct' must be integers"):
        cli.load_result_file(bad_totals_type)

    mismatch_totals = _write_json(
        tmp_path / "mismatch.json",
        {"questions": 2, "correct": 1, "per_question": [{"index": 0, "correct": True}]},
    )
    with pytest.raises(DataError, match="do not add up"):
        cli.load_result_file(mismatch_totals)

    bad_speed = _write_json(
        tmp_path / "bad_speed.json",
        {"tokens_per_second": -1, "per_question": [{"index": 0, "correct": True}]},
    )
    with pytest.raises(DataError, match="'tokens_per_second' must be a number greater than 0"):
        cli.load_result_file(bad_speed)


def test_main_exits_with_run_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["release_gate.cli", "--data-dir", str(DATA), "--candidate", "q8_0"])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 0


def test_readme_cli_example_reproduces_published_hold(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## GitHub Action (CI Gate in 1 Minute)", 1)[1].split("\n## ", 1)[0]
    match = re.search(r"```bash\n(.*?)\n```", section, re.DOTALL)
    assert match is not None
    tokens = shlex.split(match.group(1).strip())
    assert tokens[:3] == ["python", "-m", "release_gate.cli"]

    monkeypatch.chdir(ROOT)
    code = cli.run(tokens[3:])
    captured = capsys.readouterr()

    assert code == 1
    assert captured.err == ""
    assert "## Release gate: **hold** (`q4_k_m` vs `f16`)" in captured.out
    assert "| Lost / gained | 59 / 26 (+3.2 pts net loss) |" in captured.out
    assert "2.60 times as fast" in captured.out
    assert "2.03 GB of memory at its peak" in captured.out
    assert "Additional decision: inferior." in captured.out

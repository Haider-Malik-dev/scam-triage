import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import joblib
import pandas as pd
import pytest
from typer.testing import CliRunner

from scamtriage import data
from scamtriage.cli import app
from tests.conftest import make_rows

runner = CliRunner()


@pytest.fixture(scope="module")
def model(raw_csv, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "triage.joblib"
    result = runner.invoke(app, ["train", "--data", str(raw_csv), "--out", str(path)])
    assert result.exit_code == 0, result.output
    return path


def test_check_explains_and_advises(model):
    text = "Crown bank: your card is blocked, verify now at https://example.com/x"
    result = runner.invoke(app, ["check", text, "--model", str(model)])
    assert result.exit_code == 0, result.output
    assert "banking" in result.output
    assert "Tactic: time/urgency" in result.output
    assert "number printed on your card" in result.output


@pytest.mark.parametrize(
    ("text", "warned"),
    [
        ("Your WhatsApp code is 493-218. Don\u2019t share this code with others", True),
        ("Hi, I sent you a 6 digit code by mistake, can you pass it to me please", True),
        ("I sent you my code by mistake, can you pass it on", True),
        ("can you help me receive a code, I am locked out of my page", True),
        ("Crown bank: your O\u200bTP is 482913 for a payment of 250.00", True),
        ("Use promo code SAVE20 for your next order", False),
        ("Please share the pickup code with the courier, we sent you a voucher code", False),
        ("Your parcel is held, enter your post code at https://example.com/x", False),
    ],
)
def test_a_sign_in_code_is_to_be_kept_from_everyone(model, text, warned):
    result = runner.invoke(app, ["check", text, "--model", str(model)])
    assert ("Next: Do not give the code to anyone" in result.output) is warned


def test_check_does_not_claim_to_know_a_single_word(model):
    result = runner.invoke(app, ["check", "bank", "--model", str(model)])
    assert result.output.startswith("Too few words to go by.")
    assert "Not sure. Closest match: banking" in result.output


def test_check_reads_stdin_and_writes_json(model):
    result = runner.invoke(
        app, ["check", "-", "--json", "--model", str(model)], input="Hi mum my phone broke"
    )
    assert json.loads(result.output)["type"] == "hey mum/dad"


def _run_with_windows_pipes(*args, **kwargs):
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    command = [sys.executable, "-m", "scamtriage.cli", *map(str, args)]
    return subprocess.run(command, capture_output=True, env=env, **kwargs)


def test_a_saved_message_reads_the_same_as_a_pasted_one(model):
    text = "Crown bank: your card\u2013blocked\u2013verify it\u2019s you now"
    piped = _run_with_windows_pipes(
        "check", "-", "--json", "--model", model, input=text.encode("utf-8")
    )
    pasted = runner.invoke(app, ["check", text, "--json", "--model", str(model)])
    assert piped.returncode == 0, piped.stderr.decode()
    assert json.loads(piped.stdout) == json.loads(pasted.output)


def test_campaigns_with_an_emoji_can_be_redirected(tmp_path):
    path = tmp_path / "reports.csv"
    path.write_text("text\nWin \u20b95000 now \U0001f381\n", encoding="utf-8")
    done = _run_with_windows_pipes("campaigns", path)
    assert done.returncode == 0, done.stderr.decode()
    assert "Win \u20b95000 now \U0001f381" in done.stdout.decode("utf-8")


def test_sort_adds_the_verdict_and_campaign_to_every_row(model, tmp_path):
    texts = [
        "Crown bank: your card is blocked, verify now at https://example.com/x",
        "https://example.com/only-a-link",
        "Ihr Paket konnte leider nicht zugestellt werden, bitte best\u00e4tigen",
        "Crown bank: your card is blocked, verify now at https://example.org/y",
    ]
    rows = pd.DataFrame({"ref": ["007", "", "NA", "9"], "body": texts, "triage_type": "old"})
    rows.to_csv(tmp_path / "in.csv", index=False)
    out = tmp_path / "out.csv"
    args = [str(tmp_path / "in.csv"), "--column", "body", "--out", str(out), "--model", str(model)]
    result = runner.invoke(app, ["sort", *args])
    assert result.exit_code == 0, result.output

    made = pd.read_csv(out, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(made[["ref", "body"]], rows[["ref", "body"]])
    assert made["triage_sure"].tolist() == ["yes", "", "no", "yes"]
    assert made["triage_campaign"].tolist() == ["0", "", "1", "0"]
    assert "2 banking" in result.output
    assert "1 not sure" in result.output
    assert "1 without words" in result.output

    single = runner.invoke(app, ["check", texts[0], "--json", "--model", str(model)])
    verdict = json.loads(single.output)
    assert made.loc[0, "triage_type"] == verdict["type"] == "banking"
    assert made.loc[0, "triage_tactics"] == "; ".join(verdict["tactics"])
    assert float(made.loc[0, "triage_probability"]) == round(verdict["probability"], 3)


@pytest.mark.parametrize(
    ("encoding", "separator"),
    [("utf-8", ","), ("utf-8-sig", ","), ("cp1252", ","), ("cp1252", ";"), ("utf-16", "\t")],
)
def test_sort_keeps_the_text_of_a_file_saved_by_excel(model, tmp_path, encoding, separator):
    rows = pd.DataFrame(
        {
            "ref": ["1", "2"],
            "text": [
                "Crown bank: it\u2019s blocked; \u20ac20",
                "Hi mum \u2013 my phone broke",
            ],
        }
    )
    path, out = tmp_path / "in.csv", tmp_path / "out.csv"
    rows.to_csv(path, index=False, encoding=encoding, sep=separator)
    result = runner.invoke(app, ["sort", str(path), "--out", str(out), "--model", str(model)])
    assert result.exit_code == 0, result.output
    assert ("read as Windows-1252" in result.stderr) is (encoding == "cp1252")

    # Excel needs the mark to see that a file is UTF-8, and other programs do without.
    assert out.read_bytes().startswith(b"\xef\xbb\xbf") is (encoding != "utf-8")
    kept = pd.read_csv(out, dtype=str, sep=";" if separator == ";" else ",")
    pd.testing.assert_frame_equal(kept[["ref", "text"]], rows)


@pytest.mark.parametrize("command", ["sort", "campaigns", "evaluate"])
def test_a_result_that_cannot_be_written_is_noticed_first(command, model, tmp_path, monkeypatch):
    def too_late(*args):
        raise AssertionError("the work was done before its result was refused")

    for name in ("run_evaluation", "summarise", "assign"):
        monkeypatch.setattr(f"scamtriage.cli.{name}", too_late)
    source, taken = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text("text\nYour parcel is held\n", encoding="utf-8")
    taken.mkdir()  # refused like a file that Excel has open, and also on Linux
    args = ["--data", str(source)] if command == "evaluate" else [str(source)]
    if command == "sort":
        args += ["--model", str(model)]
    result = runner.invoke(app, [command, *args, "--out", str(taken)])
    assert result.exit_code == 2, result.output
    assert result.stderr.startswith(f"cannot write {taken}: ")


def test_a_run_that_fails_leaves_no_empty_result(tmp_path):
    out = tmp_path / "new" / "sorted.csv"
    result = runner.invoke(
        app, ["sort", "none.csv", "--out", str(out), "--model", str(tmp_path / "none")]
    )
    assert result.exit_code == 2
    assert not out.exists()


def test_a_folder_given_as_reports_is_named(tmp_path):
    result = runner.invoke(app, ["campaigns", str(tmp_path)])
    assert result.exit_code == 2
    assert result.stderr.startswith(f"{tmp_path}: ")


def test_campaigns_counts_reports(raw_csv, tmp_path):
    out = tmp_path / "campaigns.csv"
    result = runner.invoke(app, ["campaigns", str(raw_csv), "--similar", "0.3", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert f"3 campaigns in {len(make_rows())} reports" in result.output
    assert out.exists()


def test_reports_without_words_are_not_a_campaign(tmp_path):
    path = tmp_path / "reports.csv"
    links = [f"https://example.com/{i}" for i in range(4)]
    path.write_text("\n".join(["text", *links, '""', "Your parcel is held"]), encoding="utf-8")
    result = runner.invoke(app, ["campaigns", str(path)])
    assert result.exit_code == 0, result.output
    assert "1 reports, 1 wordings: Your parcel is held" in result.output
    assert "1 campaigns in 1 reports" in result.output
    assert "left out 5 reports without words" in result.output


def test_campaigns_names_the_columns_when_one_is_missing(raw_csv):
    result = runner.invoke(app, ["campaigns", str(raw_csv), "--column", "body"])
    assert result.exit_code == 2
    assert "scam_type" in result.output


def test_evaluate_before_download_says_what_to_run(tmp_path):
    result = runner.invoke(app, ["evaluate", "--data", str(tmp_path / "none.csv")])
    assert result.exit_code == 2
    assert "scamtriage download" in result.output


@pytest.mark.parametrize("command", ["campaigns", "train --data"])
def test_an_empty_file_is_named(command, tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    result = runner.invoke(app, [*command.split(), str(path)])
    assert result.exit_code == 2
    assert result.stderr.startswith(f"{path}: ")


@pytest.mark.parametrize("content", ["cut short", b"", b"not a model", "something else"])
def test_a_model_file_that_cannot_be_used_is_named(model, tmp_path, content):
    path = tmp_path / "model.joblib"
    if content == "cut short":
        path.write_bytes(model.read_bytes()[:5000])
    elif content == "something else":
        joblib.dump({"type": "banking"}, path)
    else:
        path.write_bytes(content)
    result = runner.invoke(app, ["check", "your card is blocked", "--model", str(path)])
    assert result.exit_code == 2
    assert result.stderr.startswith(f"{path} ")
    assert "scamtriage train" in result.stderr


def test_training_that_is_stopped_keeps_the_old_model(raw_csv, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"the old model")

    def stopped(model, target, **options):
        Path(target).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr("scamtriage.cli.joblib.dump", stopped)
    runner.invoke(app, ["train", "--data", str(raw_csv), "--out", str(path)])
    assert path.read_bytes() == b"the old model"


@pytest.mark.parametrize("source", ["missing.csv", "changed.csv"])
def test_a_failed_download_is_reported_and_leaves_no_file(source, tmp_path, monkeypatch):
    (tmp_path / "changed.csv").write_text("not the dataset", encoding="utf-8")
    url = (tmp_path / source).as_uri()
    monkeypatch.setattr(data, "download", partial(data.download, url=url))
    result = runner.invoke(app, ["download", "--data", str(tmp_path / "out" / "reports.csv")])
    assert result.exit_code == 2
    assert "download failed: " in result.stderr
    assert not list((tmp_path / "out").iterdir())


def test_a_changed_download_is_refused(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("not the dataset", encoding="utf-8")
    dest = tmp_path / "data" / "reports.csv"
    with pytest.raises(data.DataError, match="checksum"):
        data.download(dest, url=source.as_uri())
    assert not dest.exists()

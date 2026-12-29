import json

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


def test_check_reads_stdin_and_writes_json(model):
    result = runner.invoke(
        app, ["check", "-", "--json", "--model", str(model)], input="Hi mum my phone broke"
    )
    assert json.loads(result.output)["type"] == "hey mum/dad"


def test_campaigns_counts_reports(raw_csv, tmp_path):
    out = tmp_path / "campaigns.csv"
    result = runner.invoke(app, ["campaigns", str(raw_csv), "--similar", "0.3", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert f"3 campaigns in {len(make_rows())} reports" in result.output
    assert out.exists()


def test_campaigns_names_the_columns_when_one_is_missing(raw_csv):
    result = runner.invoke(app, ["campaigns", str(raw_csv), "--column", "body"])
    assert result.exit_code == 2
    assert "scam_type" in result.output


def test_evaluate_before_download_says_what_to_run(tmp_path):
    result = runner.invoke(app, ["evaluate", "--data", str(tmp_path / "none.csv")])
    assert result.exit_code == 2
    assert "scamtriage download" in result.output


def test_a_changed_download_is_refused(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("not the dataset", encoding="utf-8")
    dest = tmp_path / "data" / "reports.csv"
    with pytest.raises(data.DataError, match="checksum"):
        data.download(dest, url=source.as_uri())
    assert not dest.exists()

"""Command line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import typer

from scamtriage import data
from scamtriage.advice import TACTIC_MEANING, advice
from scamtriage.campaigns import SIMILAR, assign, summarise
from scamtriage.clean import skeleton
from scamtriage.evaluate import evaluate as run_evaluation
from scamtriage.evaluate import one_per_wording
from scamtriage.model import Triage

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

DataPath = Annotated[Path, typer.Option("--data", help="CSV written by `scamtriage download`")]
DEFAULT_DATA = Path("data/reports.csv")
DEFAULT_MODEL = Path("models/triage.joblib")


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(2)


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise _fail(f"{path} not found. Run `scamtriage download` first.")
    try:
        return data.load(path)
    except ValueError as error:  # DataError, and what pandas raises for a file it cannot parse
        raise _fail(f"{path}: {error}") from error


def _messages(path: Path, column: str) -> pd.DataFrame:
    """A CSV of someone's own reports, with every cell as text."""
    if not path.exists():
        raise _fail(f"{path} not found")
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="replace")
    except ValueError as error:
        raise _fail(f"{path}: {error}") from error
    if column not in frame:
        raise _fail(f"no column {column!r}; the file has {', '.join(frame.columns)}")
    return frame


@app.callback()
def _utf8_pipes() -> None:
    # Windows gives pipes the local code page. That garbles the curly quotes of a saved message,
    # and it has no character for the emoji in a reported one.
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8")


@app.command()
def download(dest: DataPath = DEFAULT_DATA) -> None:
    """Fetch the labelled reports (9.5 MB) and verify the checksum."""
    try:
        typer.echo(f"saved {data.download(dest)}")
    except (OSError, data.DataError) as error:  # OSError covers a lost or refused connection
        raise _fail(f"download failed: {error}") from error


@app.command()
def evaluate(
    path: DataPath = DEFAULT_DATA,
    out: Annotated[Path, typer.Option(help="Where to write the scores")] = Path(
        "reports/scores.json"
    ),
) -> None:
    """Score the models on campaigns they have not seen."""
    report = run_evaluation(_load(path))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key in ("every_report", "one_per_wording", "unseen_campaigns"):
        result = report[key]
        typer.echo(f"{key.replace('_', ' ')}: {result['messages']} messages")
        table = pd.DataFrame(result["types"]).T[["accuracy", "macro_f1"]]
        typer.echo(table.astype(float).round(3).to_string())
    typer.echo(f"saved {out}")


@app.command()
def train(path: DataPath = DEFAULT_DATA, out: Path = DEFAULT_MODEL) -> None:
    """Fit on every wording in the dataset and save the model."""
    rows = one_per_wording(_load(path))
    model = Triage().fit(rows["clean"], rows["type"], rows["tactics"])
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out, compress=3)
    typer.echo(f"saved {out}, trained on {len(rows)} wordings")


@app.command()
def check(
    message: Annotated[str, typer.Argument(help="The text message, or - to read it from stdin")],
    model: Path = DEFAULT_MODEL,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Say which kind of scam a suspicious message resembles, how it works on you, and what to do.

    This does not decide whether a message is genuine.
    """
    if not model.exists():
        raise _fail(f"{model} not found. Run `scamtriage train` first.")
    text = sys.stdin.read() if message == "-" else message
    try:
        verdict = joblib.load(model).explain(text)
    except data.DataError as error:
        raise _fail(str(error)) from error
    if as_json:
        typer.echo(json.dumps({**vars(verdict), "confident": verdict.confident}))
        return
    if verdict.unfamiliar:
        typer.echo(
            "Most words are new to the model. It only reads English, so treat this as a guess."
        )
    label = "Resembles" if verdict.confident else "Not sure. Closest match"
    typer.echo(f"{label}: {verdict.type} ({verdict.probability:.0%})")
    if verdict.because:
        typer.echo("Because of: " + ", ".join(verdict.because))
    for name in verdict.tactics:
        typer.echo(f"Tactic: {name}, {TACTIC_MEANING[name]}")
    typer.echo("Next: " + advice(verdict.type))


@app.command()
def sort(
    reports: Annotated[Path, typer.Argument(help="CSV with one reported message per row")],
    out: Annotated[Path, typer.Option(help="The same rows with the five new columns")],
    column: Annotated[str, typer.Option(help="Column that holds the message")] = "text",
    model: Path = DEFAULT_MODEL,
    similar: Annotated[float, typer.Option(min=0.1, max=1.0)] = SIMILAR,
) -> None:
    """Add the type, tactics and campaign to every message in a CSV file."""
    if not model.exists():
        raise _fail(f"{model} not found. Run `scamtriage train` first.")
    frame = _messages(reports, column)
    # joblib files run code when loaded. Only open models you trained yourself.
    verdicts = joblib.load(model).explain_all(frame[column].tolist())
    read = [v is not None for v in verdicts]
    known = [v for v in verdicts if v is not None]
    added = pd.DataFrame(
        {
            "triage_type": [v.type for v in known],
            "triage_probability": [f"{v.probability:.3f}" for v in known],
            "triage_sure": ["yes" if v.confident else "no" for v in known],
            "triage_tactics": ["; ".join(v.tactics) for v in known],
            # The same numbers as in the file that `campaigns --out` writes.
            "triage_campaign": assign(frame.loc[read, column], similar).astype(str),
        },
        index=frame.index[read],
    )
    # Cells stay empty for a message without words.
    frame = frame.drop(columns=added.columns, errors="ignore").join(added)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, lineterminator="\n")
    sure = added.loc[added["triage_sure"] == "yes", "triage_type"]
    for kind, count in sure.value_counts().items():
        typer.echo(f"{count:>6} {kind}")
    typer.echo(f"{len(added) - len(sure):>6} not sure, for a person to read")
    if len(added) < len(frame):
        typer.echo(f"{len(frame) - len(added):>6} without words")
    typer.echo(f"saved {out}")


@app.command()
def campaigns(
    reports: Annotated[Path, typer.Argument(help="CSV with one reported message per row")],
    column: Annotated[str, typer.Option(help="Column that holds the message")] = "text",
    similar: Annotated[float, typer.Option(min=0.1, max=1.0)] = SIMILAR,
    top: Annotated[int, typer.Option(min=1)] = 10,
    out: Annotated[Path | None, typer.Option(help="Write every campaign to this CSV")] = None,
) -> None:
    """Group reports that are versions of one message, largest group first."""
    frame = _messages(reports, column)
    texts = frame.loc[frame[column].map(skeleton) != "", column]
    table = summarise(texts, similar)
    for row in table.head(top).itertuples():
        example = " ".join(row.example.split())
        typer.echo(f"{row.reports:>6} reports, {row.wordings} wordings: {example[:100]}")
    typer.echo(f"{len(table)} campaigns in {len(texts)} reports")
    if len(texts) < len(frame):
        typer.echo(f"left out {len(frame) - len(texts)} reports without words to compare")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False, lineterminator="\n")
        typer.echo(f"saved {out}")


if __name__ == "__main__":
    app()

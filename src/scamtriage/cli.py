"""Command line interface."""

from __future__ import annotations

import codecs
import io
import json
import sys
from dataclasses import dataclass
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


def _open_model(path: Path) -> Triage:
    if not path.exists():
        raise _fail(f"{path} not found. Run `scamtriage train` first.")
    try:
        # joblib files run code when loaded. Only open models you trained yourself.
        model = joblib.load(path)
    except Exception as error:  # a file that is cut short or not a model can raise anything
        raise _fail(f"{path} is not a readable model. Run `scamtriage train` again.") from error
    if not isinstance(model, Triage):
        raise _fail(f"{path} holds something else than a model. Run `scamtriage train` again.")
    return model


def _writable(path: Path) -> Path:
    """Try the file a command will write before its long part. Excel locks a file it has open."""
    new = not path.exists()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.open("ab").close()
    except OSError as error:
        raise _fail(
            f"cannot write {path}: {error.strerror}. Close it if another program has it open."
        ) from error
    if new:
        path.unlink()
    return path


@dataclass(frozen=True)
class Table:
    """A CSV of someone's own reports, with every cell as text, and how the file was written."""

    rows: pd.DataFrame
    separator: str
    encoding: str

    def save(self, rows: pd.DataFrame, out: Path) -> None:
        """Write rows the way the file came, so that the program it came from can open them."""
        # Excel takes a file for the Windows code page unless it starts with a mark.
        encoding = "utf-8" if self.encoding == "utf-8" else "utf-8-sig"
        separator = "," if self.separator == "\t" else self.separator
        rows.to_csv(out, index=False, lineterminator="\n", encoding=encoding, sep=separator)


def _encoding(content: bytes) -> str:
    """Excel saves CSV as UTF-8 with a mark, as UTF-16 or in the Windows code page."""
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        return "cp1252"
    return "utf-8-sig" if content.startswith(codecs.BOM_UTF8) else "utf-8"


def _messages(path: Path, column: str) -> Table:
    if not path.exists():
        raise _fail(f"{path} not found")
    try:
        content = path.read_bytes()
        encoding = _encoding(content)
        text = content.decode(encoding, errors="replace")
        # Excel uses semicolons where the comma is a decimal sign, and tabs in its Unicode text.
        separator = max(",;\t", key=text.partition("\n")[0].count)
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, sep=separator)
    except (ValueError, OSError) as error:  # OSError is what Windows says of a folder
        raise _fail(f"{path}: {error}") from error
    if column not in frame:
        raise _fail(f"no column {column!r}; the file has {', '.join(frame.columns)}")
    if encoding == "cp1252":
        typer.echo(f"{path} is not UTF-8, so it was read as Windows-1252", err=True)
    return Table(frame, separator, encoding)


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
    _writable(out)
    report = run_evaluation(_load(path))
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
    # Renamed only once it is complete, so stopping here leaves the model of last time.
    partial = out.with_name(out.name + ".part")
    joblib.dump(model, partial, compress=3)
    partial.replace(out)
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
    triage = _open_model(model)
    text = sys.stdin.read() if message == "-" else message
    try:
        verdict = triage.explain(text)
    except data.DataError as error:
        raise _fail(str(error)) from error
    if as_json:
        typer.echo(json.dumps({**vars(verdict), "confident": verdict.confident}))
        return
    if verdict.unfamiliar:
        typer.echo(
            "Most words are new to the model. It only reads English, so treat this as a guess."
        )
    elif verdict.too_short:
        typer.echo("Too few words to go by. Give the whole message if there is more of it.")
    label = "Resembles" if verdict.confident else "Not sure. Closest match"
    typer.echo(f"{label}: {verdict.type} ({verdict.probability:.0%})")
    if verdict.because:
        typer.echo("Because of: " + ", ".join(verdict.because))
    for name in verdict.tactics:
        typer.echo(f"Tactic: {name}, {TACTIC_MEANING[name]}")
    typer.echo("Next: " + advice(verdict.type, text))


@app.command()
def sort(
    reports: Annotated[Path, typer.Argument(help="CSV with one reported message per row")],
    out: Annotated[Path, typer.Option(help="The same rows with the five new columns")],
    column: Annotated[str, typer.Option(help="Column that holds the message")] = "text",
    model: Path = DEFAULT_MODEL,
    similar: Annotated[float, typer.Option(min=0.1, max=1.0)] = SIMILAR,
) -> None:
    """Add the type, tactics and campaign to every message in a CSV file."""
    _writable(out)
    triage = _open_model(model)
    table = _messages(reports, column)
    frame = table.rows
    verdicts = triage.explain_all(frame[column].tolist())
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
    table.save(frame, out)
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
    if out:
        _writable(out)
    source = _messages(reports, column)
    frame = source.rows
    texts = frame.loc[frame[column].map(skeleton) != "", column]
    table = summarise(texts, similar)
    for row in table.head(top).itertuples():
        example = " ".join(row.example.split())
        typer.echo(f"{row.reports:>6} reports, {row.wordings} wordings: {example[:100]}")
    typer.echo(f"{len(table)} campaigns in {len(texts)} reports")
    if len(texts) < len(frame):
        typer.echo(f"left out {len(frame) - len(texts)} reports without words to compare")
    if out:
        source.save(table, out)
        typer.echo(f"saved {out}")


if __name__ == "__main__":
    app()

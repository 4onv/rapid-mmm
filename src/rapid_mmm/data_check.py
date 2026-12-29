"""The data check before every fit, and what a fit that skipped it carries.

Every fit command calls ``before_fit`` first. A file no engine can read stops
the fit with the reader's own message (``data_file``). So does anything else
the check blocks, unless the command was given ``--skip-check "<reason>"``
and every blocking finding is one of three a fit can still run on: under a
year of history, an outcome of zero in some weeks, and, in the engines that
can fit one (``NO_SPEND_FITS``), a channel that never spends. The reason
and the findings are then written into the export (``data_check`` in
model_info.json), the model can't read better than "Usable with caution"
(``with_check``), and the report's health slide and the dashboard say why
(``sentence``).

Standard library only; the check itself (``diagnose``) needs numpy and pandas
and is imported when a fit starts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path

from . import data_file, i18n
from .errors import UserValueError, require_extra
from .health_rules import sampled
from .textfiles import write_text

CHECK = "Data check"            # the health check's name
MAX_REASON = 200
OPTION = "--skip-check"
HELP = ('fit although the data check found a problem, for one of three: under a year of history, an outcome of zero in '
        'some weeks, or, with PyMC-Marketing, a channel that never spends. The reason ("new brand, only 40 weeks of '
        'sales") is saved with the model and shown in its report and dashboard')
# hb scales a channel by its average spend and Robyn stops on a column that
# never varies, so neither can fit one with no spend. Not tried with Meridian.
# The benchmark reads no spend.
NO_SPEND_FITS = ("pymc", "arima")


def add_arguments(parser) -> None:
    """The two options about the data check, for a fit command."""
    parser.add_argument(OPTION, metavar="REASON", help=HELP)
    parser.add_argument("--strict-data", action="store_true",
                        help="also write the data check's findings to diagnosis.json in the output folder. Every "
                             "fit now stops on data that isn't ready, which used to need this option")


def reason_of(text: str | None) -> str | None:
    """The reason given with ``--skip-check``, on one line; None without one."""
    if text is None:
        return None
    reason = " ".join(str(text).split())
    if not 1 <= len(reason) <= MAX_REASON:
        raise UserValueError(
            what=f"{OPTION} needs a reason of 1 to {MAX_REASON} characters.",
            why="it is shown to whoever reads the report.",
            next_step=f'write it in quotes, for example {OPTION} "new brand, only 40 weeks of sales".')
    return reason


def _stop(text: str) -> str:
    return text if text.endswith(".") else text + "."


def _to_skip(check: Mapping, engine: str = "pymc") -> dict | None:
    """The finding as a record, when a fit with this engine may go ahead with it."""
    d = check["details"]
    if check["check"] == "structure.history":
        return {"code": "history", "weeks": d["weeks"]}
    if check["check"] == "structure.zero_spend" and engine in NO_SPEND_FITS:
        return {"code": "no_spend", "channels": list(d["no_spend"])}
    if check["check"] == "structure.values" and d["outcome_negative"] < d["outcome_not_positive"] < d["rows"]:
        return {"code": "zero_outcome", "outcome": d["outcome"],
                "rows": d["outcome_not_positive"] - d["outcome_negative"]}
    return None


def before_fit(config_path: str | Path, config: Mapping, *, extra: str, command: str, skip: str | None = None,
               currency: str | None = None, out: str | Path | None = None) -> dict | None:
    """Check a fit's data and stop the fit when it isn't ready. Returns what
    to write into the export when ``skip`` was used, else None.

    ``extra`` and ``command``: the engine's own. ``out``: where to write the
    whole check as diagnosis.json. Without it only the checks that can stop a
    fit run: the others warn, and on many channels they take minutes."""
    reason = reason_of(skip)
    if not config.get("csv_path"):
        raise UserValueError(
            what=f"the fit config {config_path} names no csv_path.",
            why="the fit reads its weekly data from that file.",
            next_step="add csv_path to the config, or write one with rapid-mmm init.")
    table = data_file.look(data_file.find(config_path, config["csv_path"]), data_file.roles(config))
    if table.skipped:
        print(data_file.skipped_note(table))
    if find_spec("numpy") is None or find_spec("pandas") is None:
        for problem in table.problems:
            raise problem
        require_extra(extra, command)
    from .diagnose import DataNotReady, checks, diagnose

    found_all = checks.structure(checks.load(config_path, currency=currency, readiness=False))
    if out:
        res = diagnose(config_path, currency=currency)
        Path(out).mkdir(parents=True, exist_ok=True)
        write_text(Path(out) / "diagnosis.json", json.dumps(res, indent=1, default=str) + "\n")
    blocking = [c for c in found_all if c["status"] == "block"]
    if not blocking:
        if reason:
            print(f"Note: {OPTION} wasn't needed, since the check found nothing that stops a fit. "
                  "The reason wasn't saved.")
        return None

    record, found = [], [_stop(e.what) for e in table.problems]
    for c in blocking:
        item = _to_skip(c, extra)
        if item:
            record.append(item)
            found.append(f"{item['outcome']} of zero in {item['rows']} row{'' if item['rows'] == 1 else 's'}."
                         if item["code"] == "zero_outcome" else c["finding"])
        elif not table.problems:            # with problems, they say the same with the row
            found.append(c["finding"])
    if len(found) == 1:
        for problem in table.problems:
            raise problem
    may_skip = len(record) == len(found)
    if may_skip and reason:
        shown = "is saved with the benchmark" if extra == "arima" else "will be shown in the report and dashboard"
        print(f"Note: fitting although the data check found: {' '.join(found)} Your reason {shown}: \"{reason}\"")
        return {"reason": reason, "findings": found, "problems": record}
    from .cli.connect import shell_word

    raise DataNotReady(
        what=f"the data check found a problem, so the fit didn't start: {' '.join(found)}",
        why="a model fitted on this data could give wrong returns.",
        next_step="fix the data and run this again." + (
            f" rapid-mmm check {shell_word(str(config_path))} lists every finding. To fit anyway, add "
            f'{OPTION} "<reason>". The reason is saved with '
            + ("the benchmark." if extra == "arima" else "the model and shown in its report and dashboard.")
            if may_skip else ""))


def for_command(args, config: Mapping, extra: str, command: str) -> dict | None:
    """``before_fit`` for a fit command, from its arguments."""
    strict = args.strict_data or config.get("data_readiness") == "strict"
    return before_fit(args.config, config, extra=extra, command=command, skip=args.skip_check,
                      currency=getattr(args, "currency", None) or None, out=args.out if strict else None)


def stamp(out_dir: str | Path, record: Mapping | None) -> None:
    """Write ``before_fit``'s record into the export's model_info.json."""
    if not record:
        return
    path = Path(out_dir) / "model_info.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info["data_check"] = dict(record)
    write_text(path, json.dumps(info, indent=2) + "\n")


# --------------------------------------------------- what the reader is told

def sentence(record: Mapping, model: str | None = None, channels: Mapping[str, str] | None = None) -> str:
    """What the check found and the reason given, in the active language, the
    reason as it was typed. ``channels``: names to show for the data's own."""
    said = []
    for p in record.get("problems") or []:
        if p["code"] == "history":
            said.append(i18n.t("a17.data_check_history", n=p["weeks"]))
        elif p["code"] == "no_spend":
            said.append(i18n.t("a17.data_check_no_spend",
                               channels=i18n.join([(channels or {}).get(c, c) for c in p["channels"]])))
        else:
            name = i18n.t("label.revenue").lower() if p["outcome"].lower() == "revenue" else p["outcome"]
            said.append(i18n.t("a17.data_check_zero", outcome=name, n=p["rows"]))
    values = {"problem": i18n.join(said), "reason": record["reason"]}
    return i18n.t("a17.data_check", model=model, **values) if model else i18n.t("a17.data_check_this", **values)


def with_check(info: Mapping, health: Mapping) -> dict:
    """``health``, with a check at REVIEW when the model was fitted on data
    the check had stopped. A health block that says nothing stays as it is, so
    a model with unknown health isn't read as one that passed with reviews."""
    record = info.get("data_check")
    if not record or not (health.get("status") or health.get("checks") or sampled(health)):
        return dict(health)
    with i18n.use(i18n.DEFAULT):
        message = str(sentence(record))
    out = {**health, "checks": [*(c for c in health.get("checks") or [] if c.get("name") != CHECK),
                                {"name": CHECK, "status": "REVIEW", "channels": [], "message": message,
                                 "record": dict(record)}]}
    if (health.get("status") or "").upper() == "PASS":
        out |= {"status": "REVIEW", "summary": f"Passed with reviews: {message}"}
    return out


def recorded(health: Mapping) -> dict | None:
    """The record ``with_check`` put in a health block, if there is one."""
    return next((c["record"] for c in health.get("checks") or [] if c.get("name") == CHECK and c.get("record")), None)

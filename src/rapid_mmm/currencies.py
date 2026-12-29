"""The currency a fit's amounts are in: the one its config names, or
``--currency`` when the config names none.

The data check asks for the currency in the config, and until 0.12.4 only
``--currency`` reached the export. So a business in euros that did as the
check said got a report in dollars (issue 144). Every command that writes an
export asks ``for_command``, which stops when the two differ.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .errors import UserValueError

HELP = "the currency of the amounts, such as EUR (default: the one the fit config names)"


def code(name: object) -> str:
    """A currency as an export holds it: a three-letter code in capitals, and
    anything else as it was given. "" for none."""
    text = str(name or "").strip()
    return text.upper() if len(text) == 3 and text.isascii() and text.isalpha() else text


def to_write(name: str) -> str:
    """The code ``rapid-mmm init`` writes in the configs, or a refusal."""
    found = code(name)
    if not (len(found) == 3 and found.isascii() and found.isalpha()):
        raise UserValueError(
            what=f"{name!r} isn't a currency code.",
            why="the configs and the reports name a currency by its three-letter code.",
            next_step="give the code, for example --currency EUR.")
    return found


def of_config(config: Mapping) -> str:
    """The currency a fit config names, by itself or in its diagnosis block; "" for none."""
    return code(config.get("currency") or (config.get("diagnosis") or {}).get("currency"))


def for_command(args, config: Mapping, *, undone: str = "Nothing was fitted.") -> str:
    """The currency a command writes into its export. ``config``: the one
    ``--config`` names, or the one saved with the model (hb) without it."""
    given, named = code(args.currency), of_config(config)
    if given and named and given.upper() != named.upper():
        file = Path(args.config).name if args.config else "the config saved with the model"
        fix = f'correct "currency" in {file}' if args.config else 'name a corrected config with --config'
        raise UserValueError(
            what=f"--currency says {given}, but {file} says {named}.",
            why="an export holds one currency, and a report shows every amount in it.",
            next_step=f"leave out --currency to use {named}, or {fix}. {undone}")
    return named or given

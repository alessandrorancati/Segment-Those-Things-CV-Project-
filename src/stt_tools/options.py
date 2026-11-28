"""
Command-line options as data: a part of the project lists its options (a list of `Option`) and `make_parser` turns
the list into an argparse parser. The list order is the order of --help and of the parsed namespace.

    OPTIONS = [
        Option("out", required=True),
        Option("tars", nargs="+", required=True),
        Option("lr-new", 1e-3),                                  # type float, from the default
        Option("unfreeze-decoder", flag=True, help="also train the whole mask decoder"),
    ]
    args = make_parser(OPTIONS, description=__doc__).parse_args(argv)
"""

import argparse
import copy
import dataclasses
from typing import Any, Callable, Iterable, Optional, Sequence


@dataclasses.dataclass(frozen=True)
class Option:
    """
    The option --<name> (args.<name with _ for ->).

    - default: its value when the option is not given (a list default is copied for every parser).
    - type: the type of the value. If None and the default is an int or a float, it is the type of the default, so
      write a float default as 1.0, never 1; otherwise the value stays a string.
    - required: the option must be given (it then has no default).
    - flag: an on/off switch, False unless given (argparse's store_true).
    - nargs, choices, help: as in argparse.
    """

    name: str
    default: Any = None
    help: Optional[str] = None
    type: Optional[Callable] = None
    required: bool = False
    flag: bool = False
    nargs: Optional[str] = None
    choices: Optional[Iterable] = None

    def but(self, **changes) -> "Option":
        """A copy with some fields changed: for example a shared option with a part's own help text."""
        return dataclasses.replace(self, **changes)

    def add_to(self, parser: argparse.ArgumentParser) -> None:
        kwargs: dict = {"help": self.help}
        if self.flag:
            kwargs["action"] = "store_true"
        elif self.required:
            kwargs["required"] = True
        else:
            kwargs["default"] = copy.copy(self.default)
        value_type = self.type
        if value_type is None and isinstance(self.default, (int, float)) and not isinstance(self.default, bool):
            value_type = type(self.default)
        if value_type is not None and not self.flag:
            kwargs["type"] = value_type
        if self.nargs is not None:
            kwargs["nargs"] = self.nargs
        if self.choices is not None:
            kwargs["choices"] = self.choices
        parser.add_argument("--" + self.name, **kwargs)


def make_parser(
    options: Sequence[Option],
    description: Optional[str] = None,
    formatter_class=argparse.HelpFormatter,
) -> argparse.ArgumentParser:
    """An argparse parser with `options`, in their order. Two options with the same name are an error."""
    names = [o.name for o in options]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"options listed twice: {repeated}")
    parser = argparse.ArgumentParser(description=description, formatter_class=formatter_class)
    for option in options:
        option.add_to(parser)
    return parser

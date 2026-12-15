"""Convert an older ``sources.py`` to the current event layout.

Old layout (still read, with a deprecation warning)::

    "EQ": {"start_time": "...", "type": "seismic", "mode": "seismic",
           "magnitude": 2.3, "latitude": 31.51, "longitude": -16.21, "depth": 0.0,
           "local": True, ...}

New layout::

    "EQ": {"start_time": "...",
           "earthquake": {"latitude": 31.51, "longitude": -16.21, "depth": 0.0,
                          "magnitude": 2.3, "local": True}, ...}

The file is edited as text, at the positions Python's parser reports, so comments,
spacing and every other field stay as they were. What changes:

- events with ``type`` starting with ``"seismic"`` get an ``"earthquake"`` dict
  built from their ``latitude``, ``longitude``, ``depth``, ``magnitude`` (and
  ``local``); those fields and ``type`` are removed;
- ``"mode": "seismic"`` is removed (the default mode, ``"load"``, does the same);
- ``type: "seismic"`` next to an existing ``earthquake`` dict is removed;
- process-chain steps ``"operation": "plot_spectrogram"`` (removed in 0.4.11) become
  ``"plot_channel_spectrogram"``, and their ``"freq_type"`` parameter ``"band"`` (the
  same name in ``exec_params["spectrogram_freq_params"]``).

Problems that need a decision (a seismic event without all four fields, coordinates
on an event that is not an earthquake) are reported and left as they are.

Command line: ``das-processor convert-sources sources.py`` (see ``--help``).
Python: ``convert_sources("sources.py")``.

``update_sources`` does the same automatically: ``load_config`` and
``create_global_params`` call it, so an outdated ``sources.py`` is converted (with a
warning and a backup) the first time it is used.
"""
from __future__ import annotations

import ast
import datetime
import difflib
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

EARTHQUAKE_FIELDS = ("latitude", "longitude", "depth", "magnitude")
#: Renamed process-chain operations: old name -> (new name, {old param: new param})
RENAMED_OPERATIONS = {"plot_spectrogram": ("plot_channel_spectrogram", {"freq_type": "band"})}
OPTIONAL_EARTHQUAKE_FIELDS = ("local",)


@dataclass
class Conversion:
    """Result of a conversion: the new text and what was done."""
    text: str
    changed: list[str] = field(default_factory=list)      # events converted, one line each
    warnings: list[str] = field(default_factory=list)     # left as they were: need a decision

    @property
    def modified(self) -> bool:
        return bool(self.changed)

    def report(self) -> str:
        lines = self.changed or ["Nothing to convert: the file already uses the current layout."]
        lines = list(lines)
        if self.warnings:
            lines += ["", "Left unchanged (check these by hand):"] + [f"  {w}" for w in self.warnings]
        return "\n".join(lines)


def _sources_dict(tree: ast.Module) -> ast.Dict:
    """The dict literal assigned to ``sources`` (the last assignment wins, as at run time)."""
    found = None
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if any(isinstance(t, ast.Name) and t.id == "sources" for t in targets):
            if not isinstance(value, ast.Dict):
                raise ValueError("`sources` is not a dict literal ({...}); convert it by hand")
            found = value
    if found is None:
        raise ValueError("no `sources = {...}` assignment found")
    return found


def _string_key(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _const_value(node):
    return node.value if isinstance(node, ast.Constant) else None


class _Text:
    """The source as UTF-8 bytes (ast column offsets count bytes) with line starts."""

    def __init__(self, text: str):
        self.data = text.encode("utf-8")
        self.line_starts = [0]
        for i, byte in enumerate(self.data):
            if byte == 0x0A:
                self.line_starts.append(i + 1)

    def offset(self, lineno: int, col: int) -> int:
        return self.line_starts[lineno - 1] + col

    def start(self, node) -> int:
        return self.offset(node.lineno, node.col_offset)

    def end(self, node) -> int:
        return self.offset(node.end_lineno, node.end_col_offset)

    def segment(self, node) -> str:
        return self.data[self.start(node):self.end(node)].decode("utf-8")


def _pair_span(text: _Text, key: ast.expr, value: ast.expr) -> tuple[int, int, str]:
    """Byte span to delete for one ``key: value`` entry: the entry, the comma after it and
    the spaces up to the next entry. When the entry is alone on its line the whole line
    goes, with its comment, which is returned (else "") so it can be kept elsewhere."""
    data = text.data
    start, end = text.start(key), text.end(value)
    i = end
    while i < len(data) and data[i:i + 1] in (b" ", b"\t"):
        i += 1
    if data[i:i + 1] == b",":
        i += 1
        while i < len(data) and data[i:i + 1] in (b" ", b"\t"):
            i += 1
    end = i
    # whole line removed when nothing else is on it (a comment may follow)
    line_start = data.rfind(b"\n", 0, start) + 1
    line_end = data.find(b"\n", end)
    line_end = len(data) if line_end < 0 else line_end
    rest = data[end:line_end].rstrip(b"\r")
    comment = ""
    if data[line_start:start].strip() == b"" and (rest == b"" or rest.startswith(b"#")):
        comment = rest.lstrip(b"#").strip().decode("utf-8")
        start, end = line_start, min(line_end + 1, len(data))
    return start, end, comment


def convert_sources_text(text: str) -> Conversion:
    """Convert the text of a ``sources.py``; see the module docstring for the rules."""
    tree = ast.parse(text)
    sources = _sources_dict(tree)
    src = _Text(text)
    edits: list[tuple[int, int, str]] = []
    result = Conversion(text)

    for event_key, event in zip(sources.keys, sources.values):
        name = _string_key(event_key) if event_key is not None else None
        label = repr(name) if name is not None else f"line {event.lineno}"
        if not isinstance(event, ast.Dict):
            result.warnings.append(f"{label}: not a dict literal, skipped")
            continue

        fields = {}
        for key, value in zip(event.keys, event.values):
            key_name = _string_key(key) if key is not None else None
            if key_name is not None:
                fields[key_name] = (key, value)

        type_value = _const_value(fields["type"][1]) if "type" in fields else None
        seismic_type = isinstance(type_value, str) and type_value.startswith("seismic")
        mode_value = _const_value(fields["mode"][1]) if "mode" in fields else None
        removed, notes = [], []

        if mode_value == "seismic":
            removed.append("mode")
            notes.append('removed "mode": "seismic"')

        if seismic_type and "earthquake" in fields:
            removed.append("type")
            notes.append(f'removed "type": {type_value!r} (it already has an "earthquake" dict)')
        elif seismic_type:
            missing = [f for f in EARTHQUAKE_FIELDS if f not in fields]
            if missing:
                result.warnings.append(
                    f"{label}: type {type_value!r} but no {', '.join(missing)}; "
                    "add them or remove the type")
            else:
                moved = list(EARTHQUAKE_FIELDS) + [f for f in OPTIONAL_EARTHQUAKE_FIELDS if f in fields]
                entries = ", ".join(f'"{f}": {src.segment(fields[f][1])}' for f in moved)
                entry = f'"earthquake": {{{entries}}}'
                # the new entry takes the place of the first field it replaces
                first = min(moved + ["type"], key=lambda f: src.start(fields[f][0]))
                key_start = src.start(fields[first][0])
                start, end, _ = _pair_span(src, *fields[first])
                # comments of the moved fields that sat alone on their lines
                comments = []
                for f in moved:
                    comment = _pair_span(src, *fields[f])[2]
                    if comment:
                        comments.append(f"{f}: {comment}")
                if start != key_start:                       # the whole line was taken
                    indent = src.data[start:key_start].decode("utf-8")
                    tail = f"  # {'; '.join(comments)}" if comments else ""
                    edits.append((start, end, f"{indent}{entry},{tail}\n"))
                else:
                    if comments:
                        line_start = src.data.rfind(b"\n", 0, start) + 1
                        indent = src.data[line_start:start]
                        indent = indent[:len(indent) - len(indent.lstrip())].decode("utf-8")
                        edits.append((line_start, line_start, f"{indent}# {'; '.join(comments)}\n"))
                    edits.append((start, end, f"{entry}, "))
                removed += [f for f in moved + ["type"] if f != first]
                notes.append(f'{", ".join(moved)} moved into "earthquake"; removed "type": {type_value!r}')
        elif "earthquake" not in fields:
            stray = [f for f in EARTHQUAKE_FIELDS + OPTIONAL_EARTHQUAKE_FIELDS if f in fields]
            if stray:
                result.warnings.append(
                    f"{label}: has {', '.join(stray)} but is not an earthquake ("
                    f"{'no type' if type_value is None else f'type {type_value!r}'}); "
                    "these fields are not used. Put them in an "
                    '"earthquake" dict if the window should start at the P arrival, '
                    "or delete them")

        if "process_chain" in fields:
            notes += _rename_operations(src, fields["process_chain"][1], edits)

        for f in removed:
            edits.append((*_pair_span(src, *fields[f])[:2], ""))
        if notes:
            result.changed.append(f"{label}: " + "; ".join(notes))

    if not edits:
        return result

    data = src.data
    # The spans do not overlap: apply them from the end so earlier offsets stay valid.
    # An insertion (empty span) goes after a deletion that ends where it starts.
    for start, end, new in sorted(edits, key=lambda e: (e[0], e[1] > e[0]), reverse=True):
        data = data[:start] + new.encode("utf-8") + data[end:]
    result.text = _tidy(text, data.decode("utf-8"))
    _check(text, result.text)
    return result


def _dict_fields(node: ast.Dict) -> dict:
    return {_string_key(k): (k, v) for k, v in zip(node.keys, node.values)
            if k is not None and _string_key(k) is not None}


def _renamed_string(src: _Text, node: ast.Constant, new: str) -> str:
    """``node``'s string literal with its text replaced, keeping the quotes."""
    literal = src.segment(node)
    return literal.replace(node.value, new, 1)


def _rename_operations(src: _Text, chain: ast.expr, edits: list) -> list[str]:
    """Edits renaming old operations (``RENAMED_OPERATIONS``) in a process chain."""
    notes = []
    if not isinstance(chain, (ast.List, ast.Tuple)):
        return notes
    for step in chain.elts:
        if not isinstance(step, ast.Dict):
            continue
        fields = _dict_fields(step)
        op = _const_value(fields["operation"][1]) if "operation" in fields else None
        if op not in RENAMED_OPERATIONS:
            continue
        new_op, params_map = RENAMED_OPERATIONS[op]
        node = fields["operation"][1]
        edits.append((src.start(node), src.end(node), _renamed_string(src, node, new_op)))
        renamed = []
        params = fields.get("params", (None, None))[1]
        if isinstance(params, ast.Dict):
            for old, new in params_map.items():
                key = _dict_fields(params).get(old, (None,))[0]
                if key is not None:
                    edits.append((src.start(key), src.end(key), _renamed_string(src, key, new)))
                    renamed.append(f"{old} -> {new}")
        notes.append(f'operation {op} -> {new_op}' + (f" ({', '.join(renamed)})" if renamed else ""))
    return notes


def _expected_chain(chain):
    if not isinstance(chain, (list, tuple)):
        return chain
    out = []
    for step in chain:
        if isinstance(step, dict) and step.get("operation") in RENAMED_OPERATIONS:
            new_op, params_map = RENAMED_OPERATIONS[step["operation"]]
            step = dict(step, operation=new_op)
            if isinstance(step.get("params"), dict):
                step["params"] = {params_map.get(k, k): v for k, v in step["params"].items()}
        out.append(step)
    return type(chain)(out)


def _tidy(old_text: str, new_text: str) -> str:
    """On the lines the conversion changed only: drop a comma left before a closing brace
    and trailing spaces. Lines that are as they were are not touched."""
    original = set(old_text.splitlines())
    lines = []
    for line in new_text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if body not in original:
            ending = line[len(body):]
            body = re.sub(r",\s*\}", "}", body).rstrip()
            line = body + ending
        lines.append(line)
    return "".join(lines)


def _expected(old: dict) -> dict:
    """What a literal old-layout ``sources`` dict becomes (used to check the text edit)."""
    new = {}
    for name, event in old.items():
        event = dict(event)
        if event.get("mode") == "seismic":
            event.pop("mode")
        kind = event.get("type")
        if isinstance(kind, str) and kind.startswith("seismic"):
            if "earthquake" in event:
                event.pop("type")
            elif all(f in event for f in EARTHQUAKE_FIELDS):
                fields = list(EARTHQUAKE_FIELDS) + [f for f in OPTIONAL_EARTHQUAKE_FIELDS if f in event]
                event["earthquake"] = {f: event.pop(f) for f in fields}
                event.pop("type")
        if "process_chain" in event:
            event["process_chain"] = _expected_chain(event["process_chain"])
        new[name] = event
    return new


def _check(old_text: str, new_text: str) -> None:
    """The new text must parse and, when both dicts are plain literals, hold exactly the
    converted events (nothing else lost or changed)."""
    new_tree = ast.parse(new_text)
    try:
        old = ast.literal_eval(_sources_dict(ast.parse(old_text)))
        new = ast.literal_eval(_sources_dict(new_tree))
    except ValueError:
        return          # not a plain literal (names or calls inside): the parse check must do
    if new != _expected(old):
        raise RuntimeError("the converted file does not hold the expected events; "
                           "nothing was written. Please report this with the file.")


def convert_sources(path, output=None, dry_run=False, backup=True) -> Conversion:
    """Convert the ``sources.py`` at ``path`` to the current layout.

    Args:
        path: The file to convert.
        output: Where to write the result. By default ``path`` itself, after saving the
                original as ``<path>.bak`` (when ``backup`` is true).
        dry_run: Only report; write nothing.
        backup: Keep ``<path>.bak`` when converting in place.

    Returns the Conversion (``.report()`` describes it). A file that needs no change is
    not rewritten.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    result = convert_sources_text(text)
    if dry_run or not result.modified:
        return result
    target = Path(output) if output else path
    if target.resolve() == path.resolve() and backup:
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    target.write_text(result.text, encoding="utf-8")
    return result


def backup_path(path) -> Path:
    """Where to keep the original of ``path``: ``<path>.bak``, or, when that file already
    exists, ``<path>.<YYYYmmdd-HHMMSS>.bak``, so an earlier backup is never overwritten."""
    path = Path(path)
    target = path.with_name(path.name + ".bak")
    if target.exists():
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        target = path.with_name(f"{path.name}.{stamp}.bak")
        n = 1
        while target.exists():
            target = path.with_name(f"{path.name}.{stamp}-{n}.bak")
            n += 1
    return target


def update_sources(path="sources.py", backup=True) -> Conversion | None:
    """Check whether the ``sources.py`` at ``path`` uses an outdated layout and, if so,
    convert it in place, with a warning.

    The original is kept as ``<path>.bak`` (or a time-stamped ``.bak`` when one already
    exists, see ``backup_path``). A file that is up to date is left untouched. A file that
    cannot be checked (missing, not valid Python, no ``sources = {...}`` literal) is not
    changed: a warning says why, and None is returned.

    Returns the Conversion (``.modified`` tells whether the file was rewritten).
    """
    from ._log import _ensure_console_handler

    path = Path(path)
    if not path.is_file():
        return None
    _ensure_console_handler()
    try:
        text = path.read_text(encoding="utf-8")
        result = convert_sources_text(text)
    except (SyntaxError, ValueError, RuntimeError) as error:
        logger.warning(f"Could not check whether {path} is up to date ({error}); it was not changed.")
        return None
    if not result.modified:
        for warning in result.warnings:
            logger.warning(f"{path}: {warning} (check this by hand)")
        return result

    saved = None
    if backup:
        saved = backup_path(path)
        shutil.copy2(path, saved)
    path.write_text(result.text, encoding="utf-8")

    kept = f" The original is saved as {saved}." if saved else ""
    logger.warning(f"{path} used an outdated layout and was updated to the current one.{kept}")
    for line in result.changed:
        logger.warning(f"  {line}")
    for warning in result.warnings:
        logger.warning(f"{path}: {warning} (check this by hand)")
    return result


def diff(old_text: str, new_text: str, name: str = "sources.py") -> str:
    """Unified diff between the original and the converted text."""
    return "".join(difflib.unified_diff(old_text.splitlines(keepends=True),
                                        new_text.splitlines(keepends=True),
                                        fromfile=name, tofile=f"{name} (converted)"))

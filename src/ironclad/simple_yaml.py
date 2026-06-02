"""Small YAML fallback parser for Ironclad's simple config files.

PyYAML is the preferred parser. This fallback intentionally supports only the
subset used by the repository configs: nested mappings, scalar lists, comments,
and primitive scalar values.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from .errors import ConfigError


def load_yaml(path: str | Path) -> Any:
    """Load YAML using PyYAML when present, falling back to a small parser."""

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        return parse_simple_yaml(text)

    loaded = yaml.safe_load(text)
    return {} if loaded is None else loaded


def parse_simple_yaml(text: str) -> Any:
    lines = _preprocess(text)
    if not lines:
        return {}
    value, index = _parse_block(lines, 0, lines[0][0])
    if index != len(lines):
        raise ConfigError(f"Could not parse YAML near line: {lines[index][1]}")
    return value


def _preprocess(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        without_comment = _strip_inline_comment(raw).rstrip()
        if not without_comment.strip():
            continue
        indent = len(without_comment) - len(without_comment.lstrip(" "))
        if indent % 2 != 0:
            raise ConfigError("Fallback YAML parser requires two-space indentation")
        lines.append((indent, without_comment.strip()))
    return lines


def _strip_inline_comment(raw: str) -> str:
    in_single = False
    in_double = False
    for index, char in enumerate(raw):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            if index == 0 or raw[index - 1].isspace():
                return raw[:index]
    return raw


def _parse_block(
    lines: list[tuple[int, str]], index: int, indent: int
) -> tuple[Any, int]:
    if index >= len(lines):
        return None, index
    current_indent, content = lines[index]
    if current_indent < indent:
        return None, index
    if current_indent != indent:
        raise ConfigError(f"Unexpected indentation near: {content}")
    if content.startswith("- "):
        return _parse_list(lines, index, indent)
    return _parse_mapping(lines, index, indent)


def _parse_list(
    lines: list[tuple[int, str]], index: int, indent: int
) -> tuple[list[Any], int]:
    values: list[Any] = []
    while index < len(lines):
        current_indent, content = lines[index]
        if current_indent < indent:
            break
        if current_indent != indent or not content.startswith("- "):
            break
        item = content[2:].strip()
        if not item:
            value, index = _parse_block(lines, index + 1, indent + 2)
            values.append(value)
            continue
        if ":" in item and not item.startswith(("'", '"')):
            key, raw_value = item.split(":", 1)
            obj: dict[str, Any] = {key.strip(): _parse_scalar(raw_value.strip())}
            index += 1
            while index < len(lines) and lines[index][0] > indent:
                child_indent, child = lines[index]
                if child_indent != indent + 2 or ":" not in child:
                    raise ConfigError(f"Unsupported list item near: {child}")
                child_key, child_raw = child.split(":", 1)
                obj[child_key.strip()] = _parse_scalar(child_raw.strip())
                index += 1
            values.append(obj)
        else:
            values.append(_parse_scalar(item))
            index += 1
    return values, index


def _parse_mapping(
    lines: list[tuple[int, str]], index: int, indent: int
) -> tuple[dict[str, Any], int]:
    values: dict[str, Any] = {}
    while index < len(lines):
        current_indent, content = lines[index]
        if current_indent < indent:
            break
        if current_indent != indent:
            raise ConfigError(f"Unexpected indentation near: {content}")
        if content.startswith("- "):
            break
        if ":" not in content:
            raise ConfigError(f"Expected key/value pair near: {content}")
        key, raw_value = content.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if raw_value:
            values[key] = _parse_scalar(raw_value)
            index += 1
        else:
            if index + 1 >= len(lines) or lines[index + 1][0] <= indent:
                values[key] = None
                index += 1
            else:
                values[key], index = _parse_block(lines, index + 1, lines[index + 1][0])
    return values, index


def _parse_scalar(value: str) -> Any:
    if value == "":
        return None
    lowered = value.lower()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if value.startswith(("'", '"')):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ConfigError(f"Invalid quoted scalar: {value}") from exc
    if value.startswith("[") or value.startswith("{"):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value

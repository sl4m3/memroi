"""Environment-variable placeholders in run configs.

Machine-specific values (where a plugin checkout lives, where token files
are kept, which local endpoint serves embeddings) are written in the
shipped configs as placeholders so the files work on any machine:

* ``${NAME}`` is replaced by the environment variable ``NAME``; an unset
  or empty variable is a load error that names it;
* ``${NAME:-default}`` falls back to ``default`` when ``NAME`` is unset or
  empty.

A value whose expansion starts with ``~/`` has the home directory
expanded, so defaults such as
``${MEMROI_SECRETS_DIR:-~/Проекты/ledgermind/ledgermind-platform/deploy/secrets}``
pass the absolute-path checks and reach subprocesses as real paths.
Values without placeholders are returned unchanged. Keys are never
expanded, and secrets themselves never go in configs: placeholders name
token *files* or env vars, not token values.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigEnvError(ValueError):
    """A placeholder names a variable that is not set and has no default."""


def expand_string(value: str, env: Mapping[str, str] | None = None) -> str:
    if "${" not in value:
        return value
    source = os.environ if env is None else env

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        current = source.get(name)
        if current:
            return current
        if default is not None:
            return default
        raise ConfigEnvError(
            f"config placeholder ${{{name}}} needs the environment variable "
            f"{name} (see .env.example)"
        )

    expanded = _PLACEHOLDER.sub(replace, value)
    if expanded.startswith("~/") or expanded == "~":
        expanded = os.path.expanduser(expanded)
    return expanded


def expand_config_env(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Return ``value`` with placeholders expanded in every string value."""

    if isinstance(value, str):
        return expand_string(value, env)
    if isinstance(value, Mapping):
        return {key: expand_config_env(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_config_env(item, env) for item in value]
    return value

"""Configuration loading with YAML + CLI --set overrides.

Adapted from Stage 4 common/config.py.
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any

import yaml


_DEFAULT_CONFIG = "config.yaml"


def _deep_update(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (mutates *base*)."""
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _set_nested(d: dict, dotted_key: str, value: str) -> None:
    """Set a value in a nested dict using dot-separated key path.

    Values are auto-cast: ``"true"``/``"false"`` → bool, numeric strings → int/float.
    """
    keys = dotted_key.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    # auto-cast
    if value.lower() in ("true", "false"):
        value = value.lower() == "true"
    else:
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                pass
    d[keys[-1]] = value


def load_config(
    argv: list[str] | None = None,
    extra_args_fn: Any | None = None,
) -> tuple[dict, argparse.Namespace]:
    """Load configuration from YAML, env vars, and CLI overrides.

    Precedence (highest → lowest):
        1. ``--set key.path=value`` CLI flags
        2. ``MMRM_*`` environment variables (``MMRM_SEED=123`` → ``seed: 123``)
        3. YAML file specified by ``--config``
        4. Built-in defaults

    Parameters
    ----------
    argv : list[str] | None
        Command-line arguments. ``None`` → ``sys.argv[1:]``.
    extra_args_fn : callable | None
        Optional callback ``fn(parser)`` to add experiment-specific CLI flags.

    Returns
    -------
    cfg : dict
        Merged configuration dictionary.
    args : argparse.Namespace
        Parsed CLI arguments (includes any extras added by *extra_args_fn*).
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=_DEFAULT_CONFIG, type=str)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    if extra_args_fn is not None:
        extra_args_fn(parser)
    args = parser.parse_args(argv)

    # --- YAML ---
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    # --- env vars ---
    for key, val in os.environ.items():
        if key.startswith("MMRM_"):
            dotted = key[5:].lower().replace("__", ".")
            _set_nested(cfg, dotted, val)

    # --- CLI --set overrides ---
    for ov in args.overrides:
        if "=" not in ov:
            raise ValueError(f"--set expects key=value, got: {ov!r}")
        k, v = ov.split("=", 1)
        _set_nested(cfg, k, v)

    return cfg, args


def get(cfg: dict, dotted_key: str, default: Any = None) -> Any:
    """Retrieve a value from nested dict using ``'a.b.c'`` syntax."""
    keys = dotted_key.split(".")
    d = cfg
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d

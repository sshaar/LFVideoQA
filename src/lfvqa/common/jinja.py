"""Jinja2 prompt renderer.

`make_renderer(prompts_dir)` returns a `render(name, **vars)` callable that
loads `<name>.jinja` from `prompts_dir`. StrictUndefined makes missing
variables raise instead of silently rendering as empty strings — important
when prompts are the system's primary control surface.
"""

from pathlib import Path
from typing import Callable

from jinja2 import Environment, FileSystemLoader, StrictUndefined


def make_renderer(prompts_dir: Path | str) -> Callable[..., str]:
    env = Environment(
        loader=FileSystemLoader(str(prompts_dir)),
        undefined=StrictUndefined,
        keep_trailing_newline=False,
    )

    def render(name: str, **vars) -> str:
        return env.get_template(f"{name}.jinja").render(**vars)

    return render

"""Prompt templates, one Markdown file per call site.

Prompts live next to the code that uses them but outside Python strings, so they
can be reviewed and changed without touching the logic. ``{placeholders}`` are
filled with ``str.format``.
"""

from functools import cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent


@cache
def load_prompt(name: str) -> str:
    """Template text of ``<name>.md``.

    Raises:
        FileNotFoundError: If the template does not exist.
    """
    path = PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template {name}.md not found")
    return path.read_text(encoding="utf-8")

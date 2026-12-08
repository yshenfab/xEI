from __future__ import annotations

from importlib.resources import files


def _read_asset(name: str) -> str:
    return (
        files("core.gui")
        .joinpath("web_console_static", name)
        .read_text(encoding="utf-8")
    )


INDEX_HTML = _read_asset("index.html")
APP_CSS = _read_asset("app.css")
APP_JS = _read_asset("app.js")

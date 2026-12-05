import os
import tomllib
from contextlib import contextmanager
from pathlib import Path

KEYS = {
    "database_url", "data_dir", "x_user", "cookies_from_browser", "gallery_dl",
    "publish", "unpublish", "gpu_lock", "gpu_idle_seconds", "device",
}


@contextmanager
def configuration():
    explicit = os.environ.get("XSAVED_CONFIG")
    default = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "xsaved/config.toml"
    path = Path(explicit).expanduser() if explicit else default
    settings = {}
    if explicit or path.exists():
        with path.open("rb") as stream:
            values = tomllib.load(stream)
        for key, value in values.items():
            if key not in KEYS or type(value) not in ((str, int, float) if key == "gpu_idle_seconds" else (str,)):
                raise ValueError(f"{path}: invalid setting {key}")
            if key in {"data_dir", "gpu_lock"} and value:
                value = str(path.parent / Path(value).expanduser())
            name = f"XSAVED_{key.upper()}"
            if name not in os.environ:
                settings[name] = str(value)
    os.environ.update(settings)
    try:
        yield
    finally:
        for name in settings:
            os.environ.pop(name, None)

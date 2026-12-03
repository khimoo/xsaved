import os
import shlex
import subprocess


class PublishError(Exception):
    pass


def _run(name: str, command: str, **kwargs) -> None:
    try:
        code = subprocess.run(shlex.split(command), **kwargs).returncode
    except (OSError, ValueError) as e:
        raise PublishError(f"{name}: {e}") from e
    if code:
        raise PublishError(f"{name} exited with {code}")


def publish() -> None:
    if command := os.environ.get("XSAVED_PUBLISH"):
        _run("XSAVED_PUBLISH", command)


def unpublish(paths: list[str]) -> None:
    if paths and (command := os.environ.get("XSAVED_UNPUBLISH")):
        _run("XSAVED_UNPUBLISH", command, input="\n".join(paths) + "\n", text=True)

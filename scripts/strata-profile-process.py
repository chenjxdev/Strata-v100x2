#!/usr/bin/env python3
"""Find or stop this user's Strata HTTP processes by their exact config path."""

import argparse
import os
import signal
from pathlib import Path


def profile_pids(config):
    wanted = config.resolve()
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            args = (process / "cmdline").read_bytes().decode(errors="surrogateescape").split("\0")
            if not any(Path(arg).parts[-2:] == ("serve", "server.py") for arg in args[1:]) and not any(
                flag == "-m" and module == "serve.server" for flag, module in zip(args, args[1:])
            ):
                continue
            if "--config" not in args:
                continue
            profile = Path(args[args.index("--config") + 1])
            if not profile.is_absolute():
                profile = (process / "cwd").resolve(strict=True) / profile
            if profile.resolve() == wanted:
                yield int(process.name)
        except (OSError, IndexError):
            continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--stop", action="store_true")
    options = parser.parse_args()
    for pid in profile_pids(options.config):
        if options.stop:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
        print(pid)


if __name__ == "__main__":
    main()

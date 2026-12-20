"""Standalone 60-second showcase for `jubilee-git` (`jbit`; legacy alias `jit`).

Run directly:
    python examples/demo_60s.py
or via the CLI:
    jbit demo
"""

from __future__ import annotations

import sys

from jubilee_git.demo import run_demo


def main() -> int:
    summary = run_demo(verbose=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

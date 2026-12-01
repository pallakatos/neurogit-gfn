"""Module CLI entrypoint (`python -m gfn`)."""

from __future__ import annotations

import sys

from gfn.studio import main

if __name__ == "__main__":
    sys.exit(main())

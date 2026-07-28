"""Make `import cornish_mtu` resolve to `src/` even without an editable install.

`pip install -e .[dev]` is the documented setup, but putting `src/` on the path
here means `pytest` also works straight from a fresh clone (and in CI before the
install step), which keeps the pure-surrogate tests runnable with nothing but
torch + numpy present.
"""

import pathlib
import sys

SRC = pathlib.Path(__file__).resolve().parent / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

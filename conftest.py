"""Make `import cornish_mtu` resolve to `src/` even without an editable install.

`pip install -e .[dev]` is the documented setup, but putting `src/` on the path
here means `pytest` also works straight from a fresh clone (and in CI before the
install step), which keeps the pure-surrogate tests runnable with nothing but
torch + numpy present.
"""

import os
import pathlib
import sys

SRC = pathlib.Path(__file__).resolve().parent / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Cap intra-op threads BEFORE torch is imported anywhere.
#
# The tests train small synthetic networks, which are dominated by per-op launch
# overhead rather than arithmetic -- so torch's default of one thread per core is
# pure overhead, and on a busy machine it is far worse than that. Measured on a
# 32-core box while an unrelated job held ~3 cores: `test_line_of_action.py` went
# from 3.2 s standalone to 231 s in the suite, because every torch process was
# trying to spread each tiny op across all 32 cores at once.
#
# Capping also makes timings reproducible, which matters more than raw speed: a
# suite whose duration depends on what else the machine is doing cannot be used
# to notice that a test has become slow. Override with CORNISH_MTU_THREADS.
_THREADS = os.environ.get("CORNISH_MTU_THREADS", "4")
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)

try:
    import torch

    torch.set_num_threads(int(_THREADS))
except ImportError:                                    # torch-free environments
    pass

"""Check the public API in a clean interpreter, independent of test collection order."""

import subprocess
import sys


def test_lazy_public_exports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import vectorcompiler as vc

assert "vectorcompiler.client" not in sys.modules
assert "vectorcompiler.neural" not in sys.modules
assert set(vc.__all__) <= set(dir(vc))
for name in vc.__all__:
    value = getattr(vc, name)
    assert vars(vc)[name] is value, name
""",
        ],
        check=True,
    )

"""Compact CI annotations: which tests failed, and on which CPU (stdlib only; used by .github/workflows/tests.yml).

GitHub shows about 10 annotations per step and anonymous readers cannot open the logs, so one annotation per failing
line loses test names. This script puts many lines into each annotation (newlines are encoded as %0A).

    python tools/ci_report.py env                      # CPU model, numpy.show_runtime() and one notice with both
    python tools/ci_report.py failures pytest.log 1    # exit status of pytest; the script itself always exits 0

``failures`` reports the FAILED / ERROR lines of the pytest short summary (run pytest with ``-rfE``). A non-zero
status without such lines (collection crash, kill, internal error) reports the log tail instead. Status 0 prints
nothing. It never decides the job result: the workflow step exits with the pytest status.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

LINE_CHARS = 420          # one test: node id, message, measured error and tolerance
CHUNK_CHARS = 3600        # GitHub cuts an annotation message at about 4096 characters
MAX_CHUNKS = 6            # below the limit of about 10 annotations per step
TAIL_LINES = 40

_SUMMARY = re.compile(r"^(FAILED|ERROR) \S")


def escape(text: str) -> str:
    """Workflow-command escaping of a message."""
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def failure_lines(log: str) -> list[str]:
    """FAILED / ERROR lines of the pytest short summary, shortened, in order and without repeats."""
    seen = dict.fromkeys(x.strip().replace("src/dlab/tests/", "") for x in log.splitlines() if _SUMMARY.match(x))
    return [x if len(x) <= LINE_CHARS else x[:LINE_CHARS - 3] + "..." for x in seen]


def chunks(lines: list[str], size: int = CHUNK_CHARS) -> list[str]:
    """Join lines into blocks of at most ``size`` characters, never splitting a line."""
    out: list[str] = []
    for x in lines:
        if out and len(out[-1]) + 1 + len(x) <= size:
            out[-1] += "\n" + x
        else:
            out.append(x)
    return out


def failures(log: str, status: int) -> list[str]:
    """Workflow commands describing a failed pytest run; empty for status 0."""
    if status == 0:
        return []
    lines = failure_lines(log)
    if not lines:
        tail = "\n".join(x[:LINE_CHARS] for x in log.splitlines()[-TAIL_LINES:])
        return [f"::error title=pytest exit {status}, no failing test named%3A log tail::{escape(tail[-CHUNK_CHARS:])}"]
    blocks = chunks(lines)
    if len(blocks) > MAX_CHUNKS:     # keep every node id readable: drop the messages, then say what is left out
        blocks = chunks([x.split(" - ")[0] for x in lines])
    shown = blocks[:MAX_CHUNKS]
    out = [f"::error title={len(lines)} failing tests ({i}/{len(shown)})::{escape(b)}" for i, b in enumerate(shown, 1)]
    if len(blocks) > MAX_CHUNKS:
        hidden = sum(b.count("\n") + 1 for b in blocks[MAX_CHUNKS:])
        out.append(f"::error title=List cut::{hidden} more failing tests are only in the log")
    return out


def cpu_model() -> str:
    """CPU model name (Linux /proc/cpuinfo), else platform.processor()."""
    try:
        for x in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if x.startswith("model name"):
                return x.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or "unknown"


def environment() -> str:
    """One line: CPU, numpy / scipy versions, SIMD extensions numpy found, BLAS core (needs threadpoolctl)."""
    import numpy as np
    import scipy
    import scipy.linalg  # noqa: F401  (loads scipy's own OpenBLAS, so that threadpoolctl lists it)
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:                                                     # numpy 1.26
        from numpy.core._multiarray_umath import __cpu_features__ as features
    simd = [k for k, on in features.items() if on and (k.startswith(("AVX", "FMA", "X86_V")))]
    try:
        from threadpoolctl import threadpool_info
        blas = sorted({f"{d.get('internal_api')} {d.get('version')} {d.get('architecture')} x{d.get('num_threads')}"
                       for d in threadpool_info()})
    except ImportError:
        blas = ["threadpoolctl missing"]
    return (f"{cpu_model()} | numpy {np.__version__}, scipy {scipy.__version__} | SIMD {' '.join(simd) or 'baseline'}"
            f" | BLAS {'; '.join(blas)}")


def main(argv: list[str]) -> int:
    if argv[:1] == ["env"] and len(argv) == 1:
        import numpy as np
        np.show_runtime()
        print(f"::notice title=CPU and numeric libraries::{escape(environment())}")
        return 0
    if argv[:1] == ["failures"] and len(argv) == 3:
        path = Path(argv[1])
        log = path.read_text(encoding="utf-8", errors="replace") if path.exists() else f"{path} was not written"
        for x in failures(log, int(argv[2])):
            print(x)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

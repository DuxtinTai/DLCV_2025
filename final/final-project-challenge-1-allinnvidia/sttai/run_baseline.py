from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from codex_pipeline.run_baseline import main  # pylint: disable=wrong-import-position

if __name__ == "__main__":
    main()

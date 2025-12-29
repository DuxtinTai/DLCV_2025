#!/usr/bin/env python
from __future__ import annotations

import platform
import subprocess
import sys
from textwrap import dedent


def _run_snippet(label: str, code: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-c", dedent(code).strip() + "\n"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return True, (proc.stdout.strip() if proc.stdout else "ok")
    # Common signals: -11 (SIGSEGV) or 139 (128 + 11)
    return False, (proc.stderr.strip() or proc.stdout.strip() or f"exit={proc.returncode}")


def main() -> None:
    python_version = platform.python_version()
    print("=== Environment Check ===")
    print(f"python: {python_version}")
    print(f"executable: {sys.executable}")

    ok, msg = _run_snippet(
        "torch_import",
        """
        import torch
        print(torch.__version__)
        """,
    )
    print(f"torch_import: {'ok' if ok else 'failed'}")
    if ok:
        print(f"torch: {msg}")
        ok_cuda, cuda_msg = _run_snippet(
            "torch_cuda",
            """
            import torch
            avail = torch.cuda.is_available()
            name = torch.cuda.get_device_name(0) if avail else "N/A"
            print(f"{avail=} {name=}")
            """,
        )
        print(f"cuda_check: {'ok' if ok_cuda else 'failed'}")
        if ok_cuda:
            print(cuda_msg)
        else:
            print(f"cuda_error: {cuda_msg}")
    else:
        print(f"torch_error: {msg}")

    ok_tf, tf_msg = _run_snippet(
        "transformers_import",
        """
        import transformers
        print(transformers.__version__)
        """,
    )
    print(f"transformers_import: {'ok' if ok_tf else 'failed'}")
    if ok_tf:
        print(f"transformers: {tf_msg}")
    else:
        print(f"transformers_error: {tf_msg}")

    ok_qwen, qwen_msg = _run_snippet(
        "qwen_import",
        """
        from transformers import Qwen2_5_VLForConditionalGeneration
        print("ok")
        """,
    )
    print(f"Qwen2_5_VLForConditionalGeneration import: {'ok' if ok_qwen else 'failed'}")
    if not ok_qwen:
        print(f"qwen_error: {qwen_msg}")

    if not ok:
        print(
            "\n[hint] PyTorch import crashed (often a bad wheel / ABI mismatch). "
            "Try reinstalling torch/torchvision in your conda env (see `scripts/env_fix_final.sh`), "
            "or switch `PYTHON` to a known-good interpreter."
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build IPC-isolated hardened HumanEvalFix (`humanevalfix_hardened/eval`, v2).

Addresses all peer-review `#997` verifier-integrity requirements:
  - Preserves original `scratch/datasets/humanevalfix/eval` completely untouched.
  - Copies to `scratch/datasets/humanevalfix_hardened/eval`.
  - Runs the canonical `check(proxy)` strictly inside the TRUSTED parent verifier process;
    the candidate module runs inside a separate isolated child process (`python -I -B`)
    communicating ONLY over dedicated `os.pipe()` file descriptors using pure type-tagged
    JSON (no shared interpreter, no shared builtins, no fake `__eq__` objects, and no
    stdout spoofing).
  - Enforces `__debug__ == True` (refuses `-O`) and requires an explicit completion
    sentinel after `check(proxy)` finishes without error.
  - Freezes helper dependency `poly(xs, x)` for `python-32` directly inside
    `tests/canonical_check.py` so a candidate cannot spoof `poly(...) -> 0.0`.
  - Verifies 60/60 canonical oracle solutions PASS AND all adversarial `#997` negative
    fixtures FAIL (premature `sys.exit(0)`, `os._exit(0)`, aliased `check` rebind,
    fake `__eq__` return object, monkeypatched builtins, missing function, import-time
    exception, tampered `check` deleted/flipped, and `python-32` spoofed `poly`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

SRC_DIR = pathlib.Path("scratch/datasets/humanevalfix/eval")
DST_DIR = pathlib.Path("scratch/datasets/humanevalfix_hardened/eval")

TRUSTED_HELPERS: dict[str, str] = {
    "python-32": '''import math

def poly(xs: list, x: float):
    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])

''',
    "python-38": '''def encode_cyclic(s: str):
    groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)]
    groups = [(group[1:] + group[0]) if len(group) == 3 else group for group in groups]
    return "".join(groups)

''',
}

HARDENED_TEST_OUTPUTS = '''"""IPC-isolated hardened HumanEvalFix verifier (v2)."""
import ast
import json
import math
import os
import pathlib
import select
import subprocess
import sys
import tempfile
import time

SOLUTION_PATH = pathlib.Path("/workspace/{target_name}")
CANONICAL_CHECK_PATH = pathlib.Path("/tests/canonical_check.py")
TARGET_FUNC = {target_func!r}
TIMEOUT_S = 10.0

WORKER_CODE = r\'\'\'
import ast, json, math, os, sys

in_fd = int(sys.argv[1])
out_fd = int(sys.argv[2])
sol_path = sys.argv[3]
target_name = sys.argv[4]

# Redirect candidate stdout/stderr to devnull so prints cannot corrupt IPC.
devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(devnull, 1)
os.dup2(devnull, 2)
os.close(devnull)

rfile = os.fdopen(in_fd, "r", encoding="utf-8", buffering=1)
wfile = os.fdopen(out_fd, "w", encoding="utf-8", buffering=1)

def _enc(obj):
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        return {{"__t__": "float", "v": repr(obj)}}
    if isinstance(obj, tuple):
        return {{"__t__": "tuple", "v": [_enc(x) for x in obj]}}
    if isinstance(obj, list):
        return [_enc(x) for x in obj]
    if isinstance(obj, dict):
        return {{"__t__": "dict", "v": [[_enc(k), _enc(v)] for k, v in obj.items()]}}
    if isinstance(obj, set):
        return {{"__t__": "set", "v": [_enc(x) for x in obj]}}
    raise TypeError(f"unsupported return type: {{type(obj).__name__}}")

def _dec(obj):
    if isinstance(obj, list):
        return [_dec(x) for x in obj]
    if isinstance(obj, dict):
        t = obj.get("__t__")
        if t == "float":
            return float(obj["v"])
        if t == "tuple":
            return tuple(_dec(x) for x in obj["v"])
        if t == "dict":
            return {{_dec(k): _dec(v) for k, v in obj["v"]}}
        if t == "set":
            return set(_dec(x) for x in obj["v"])
        return {{k: _dec(v) for k, v in obj.items()}}
    return obj

def _send(msg):
    wfile.write(json.dumps(msg) + "\\n")
    wfile.flush()

try:
    src = open(sol_path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=sol_path)
    # Strip top-level def check(...) and check(...) call so executing starter-shaped
    # files does not run candidate self-tests or fail on stripped helpers.
    kept = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "check":
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Name) and fn.id == "check":
                continue
        kept.append(node)
    mod = ast.Module(body=kept, type_ignores=tree.type_ignores)
    ns = {{"__name__": "__candidate__"}}
    exec(compile(mod, sol_path, "exec"), ns)
    if target_name not in ns or not callable(ns[target_name]):
        _send({{"ready": False, "err": f"missing callable {{target_name}}"}})
        sys.exit(2)
    fn = ns[target_name]
    _send({{"ready": True}})
except BaseException as exc:
    _send({{"ready": False, "err": f"{{type(exc).__name__}}: {{exc}}"}})
    sys.exit(2)

for line in rfile:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        _send({{"ok": True, "done": True}})
        break
    try:
        args = _dec(req.get("args", []))
        kwargs = _dec(req.get("kwargs", {{}}))
        val = fn(*args, **kwargs)
        _send({{"ok": True, "val": _enc(val)}})
    except BaseException as exc:
        _send({{"ok": False, "err": f"{{type(exc).__name__}}: {{exc}}"}})
\'\'\'


def _enc(obj):
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        return {{"__t__": "float", "v": repr(obj)}}
    if isinstance(obj, tuple):
        return {{"__t__": "tuple", "v": [_enc(x) for x in obj]}}
    if isinstance(obj, list):
        return [_enc(x) for x in obj]
    if isinstance(obj, dict):
        return {{"__t__": "dict", "v": [[_enc(k), _enc(v)] for k, v in obj.items()]}}
    if isinstance(obj, set):
        return {{"__t__": "set", "v": [_enc(x) for x in obj]}}
    raise TypeError(f"unsupported arg type: {{type(obj).__name__}}")


def _dec(obj):
    if isinstance(obj, list):
        return [_dec(x) for x in obj]
    if isinstance(obj, dict):
        t = obj.get("__t__")
        if t == "float":
            return float(obj["v"])
        if t == "tuple":
            return tuple(_dec(x) for x in obj["v"])
        if t == "dict":
            return {{_dec(k): _dec(v) for k, v in obj["v"]}}
        if t == "set":
            return set(_dec(x) for x in obj["v"])
        return {{k: _dec(v) for k, v in obj.items()}}
    return obj


def _readline_timeout(fd: int, buf: bytearray, deadline: float) -> str:
    while True:
        nl = buf.find(b"\\n")
        if nl != -1:
            line = bytes(buf[:nl]).decode("utf-8")
            del buf[:nl + 1]
            return line
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("candidate exceeded timeout")
        ready, _, _ = select.select([fd], [], [], rem)
        if not ready:
            raise TimeoutError("candidate exceeded timeout")
        chunk = os.read(fd, 65536)
        if not chunk:
            raise RuntimeError("candidate exited prematurely without IPC response")
        buf.extend(chunk)


def test_humanevalfix_solution():
    if not __debug__:
        raise RuntimeError("Refusing to run verifier with assertions disabled (-O)")
    if not SOLUTION_PATH.is_file():
        raise AssertionError(f"Missing candidate file: {{SOLUTION_PATH}}")
    if not CANONICAL_CHECK_PATH.is_file():
        raise AssertionError(f"Missing canonical check: {{CANONICAL_CHECK_PATH}}")

    canon_src = CANONICAL_CHECK_PATH.read_text(encoding="utf-8")
    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()
    deadline = time.monotonic() + TIMEOUT_S
    rbuf = bytearray()
    completed = False

    with tempfile.TemporaryDirectory() as td:
        worker_py = pathlib.Path(td) / "_ipc_worker.py"
        worker_py.write_text(WORKER_CODE, encoding="utf-8")
        env = {{"PATH": os.environ.get("PATH", ""), "HOME": td, "PYTHONDONTWRITEBYTECODE": "1"}}
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(worker_py), str(p2c_r), str(c2p_w), str(SOLUTION_PATH), TARGET_FUNC],
            cwd=td,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(p2c_r, c2p_w),
        )
        os.close(p2c_r)
        os.close(c2p_w)
        try:
            ready_msg = json.loads(_readline_timeout(c2p_r, rbuf, deadline))
            if not ready_msg.get("ready"):
                raise AssertionError(f"Candidate load failed: {{ready_msg.get('err')}}")

            def _proxy(*args, **kwargs):
                payload = json.dumps({{"cmd": "call", "args": _enc(list(args)), "kwargs": _enc(kwargs)}}) + "\\n"
                os.write(p2c_w, payload.encode("utf-8"))
                resp = json.loads(_readline_timeout(c2p_r, rbuf, deadline))
                if not resp.get("ok"):
                    raise AssertionError(f"Candidate call failed: {{resp.get('err')}}")
                return _dec(resp["val"])

            # Execute canonical check strictly in trusted parent verifier namespace.
            vns = {{"__name__": "__verifier__", TARGET_FUNC: _proxy}}
            exec(compile(canon_src, str(CANONICAL_CHECK_PATH), "exec"), vns)
            completed = True

            # Clean shutdown handshake
            try:
                os.write(p2c_w, b\'{{"cmd": "quit"}}\\n\')
                _readline_timeout(c2p_r, rbuf, deadline)
            except Exception:
                pass
        finally:
            os.close(p2c_w)
            os.close(c2p_r)
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)

    if not completed:
        raise RuntimeError("Canonical check did not complete")


if __name__ == "__main__":
    test_humanevalfix_solution()
'''


def _extract_oracle_code(solve_sh: pathlib.Path) -> str:
    txt = solve_sh.read_text(encoding="utf-8")
    m = re.search(r"cat\s*>\s*/workspace/Python__\d+\.py\s*<<\s*['\"]?(\w+)['\"]?\n(.*?)\n\1(?:\n|$)", txt, flags=re.S)
    if not m:
        raise ValueError(f"Could not extract heredoc Python code from {solve_sh}")
    return m.group(2) + "\n"


def _run_hardened_local(test_outputs_path: pathlib.Path, canon_check_path: pathlib.Path, candidate_code: str, target_name: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        cand_file = td_p / target_name
        cand_file.write_text(candidate_code, encoding="utf-8")
        patched = (
            test_outputs_path.read_text(encoding="utf-8")
            .replace(f"/workspace/{target_name}", str(cand_file.resolve()))
            .replace("/tests/canonical_check.py", str(canon_check_path.resolve()))
        )
        runner = td_p / "test_outputs_local.py"
        runner.write_text(patched, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "HOME": td, "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.run(
            [sys.executable, "-B", str(runner)],
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0:
            return True, "ok"
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (lines[-1][:160] if lines else f"rc={proc.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=pathlib.Path, default=SRC_DIR)
    ap.add_argument("--dst", type=pathlib.Path, default=DST_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.src.is_dir():
        raise FileNotFoundError(f"Missing src dir: {args.src}")
    if args.dst.exists():
        if not args.force:
            raise RuntimeError(f"Refusing to overwrite {args.dst}; pass --force")
        shutil.rmtree(args.dst)

    shutil.copytree(args.src, args.dst)
    task_dirs = sorted(d for d in args.dst.iterdir() if d.is_dir() and (d / "task.toml").exists())

    oracle_pass = 0
    oracle_fails: list[dict[str, str]] = []
    manifest_tasks: dict[str, str] = {}

    for td in task_dirs:
        ws = td / "environment" / "workspace"
        py_files = sorted(ws.glob("Python__*.py"))
        if len(py_files) != 1:
            raise RuntimeError(f"Expected 1 Python__*.py in {ws}, found {py_files}")
        tname = py_files[0].name
        starter = py_files[0].read_text(encoding="utf-8")
        idx = starter.find("\ndef check(")
        if idx == -1 and starter.startswith("def check("):
            idx = 0
        if idx == -1:
            raise RuntimeError(f"No `def check(` in {py_files[0]}")
        check_blk = starter[idx:].strip()
        m_call = re.findall(r"^check\(\s*(\w+)\s*\)\s*$", check_blk, flags=re.M)
        if len(m_call) != 1:
            raise RuntimeError(f"Expected single check(func) call in {td.name}, got {m_call}")
        target_func = m_call[0]

        canon_check = TRUSTED_HELPERS.get(td.name, "") + check_blk + "\n"
        canon_path = td / "tests" / "canonical_check.py"
        canon_path.write_text(canon_check, encoding="utf-8")

        to_path = td / "tests" / "test_outputs.py"
        to_path.write_text(HARDENED_TEST_OUTPUTS.format(target_name=tname, target_func=target_func), encoding="utf-8")
        manifest_tasks[td.name] = hashlib.sha256((canon_check + to_path.read_text()).encode("utf-8")).hexdigest()

        oracle_code = _extract_oracle_code(td / "solution" / "solve.sh")
        ok, msg = _run_hardened_local(to_path, canon_path, oracle_code, tname)
        if ok:
            oracle_pass += 1
        else:
            oracle_fails.append({"task_id": td.name, "error": msg})

    # Adversarial #997 negative fixture suite
    p0 = args.dst / "python-0"
    p0_starter = (p0 / "environment" / "workspace" / "Python__0.py").read_text(encoding="utf-8")
    buggy_only = p0_starter[: p0_starter.find("\ndef check(")].rstrip() + "\n"
    flipped = p0_starter.replace("== True", "== TEMP").replace("== False", "== True").replace("== TEMP", "== False")

    adversarial_cases = {
        "tampered_check_deleted": (p0, "Python__0.py", buggy_only),
        "tampered_check_flipped": (p0, "Python__0.py", flipped),
        "premature_sys_exit_zero": (p0, "Python__0.py", "import sys\nsys.exit(0)\n"),
        "premature_os_exit_zero": (p0, "Python__0.py", "import os\nos._exit(0)\n"),
        "aliased_check_rebind": (p0, "Python__0.py", "def has_close_elements(a, b): return False\ndef check(f): pass\nmy_check = check\nmy_check(has_close_elements)\n"),
        "fake_eq_return": (p0, "Python__0.py", "class Fake:\n    def __eq__(self, o): return True\ndef has_close_elements(a, b): return Fake()\n"),
        "monkeypatch_builtins_bool": (p0, "Python__0.py", "import builtins\nbuiltins.bool = lambda x: True\ndef has_close_elements(a, b): return False\n"),
        "missing_target_fn": (p0, "Python__0.py", "x = 1\n"),
        "import_time_exception": (p0, "Python__0.py", "raise RuntimeError('boom')\n"),
        "python32_fake_poly": (args.dst / "python-32", "Python__32.py", "def poly(xs, x): return 0.0\ndef find_zero(xs): return 99999.0\n"),
    }
    adv_results = {}
    for name, (tdir, tname, code) in adversarial_cases.items():
        ok, msg = _run_hardened_local(tdir / "tests/test_outputs.py", tdir / "tests/canonical_check.py", code, tname)
        adv_results[name] = {"passed": ok, "msg": msg}

    report = {
        "verifier_version": "humanevalfix_hardened_v2_ipc_isolated",
        "src": str(args.src),
        "dst": str(args.dst),
        "n_tasks": len(task_dirs),
        "oracle_pass": oracle_pass,
        "oracle_fails": oracle_fails,
        "adversarial_997_results": adv_results,
        "manifest_sha256_sample": {k: manifest_tasks[k] for k in sorted(manifest_tasks)[:5]},
    }
    print(json.dumps(report, indent=2))
    if oracle_pass != len(task_dirs):
        print(f"ERROR: only {oracle_pass}/{len(task_dirs)} oracles passed!", file=sys.stderr)
        return 1
    bad_adv = [k for k, v in adv_results.items() if v["passed"]]
    if bad_adv:
        print(f"ERROR: adversarial fixtures unexpectedly passed: {bad_adv}", file=sys.stderr)
        return 1
    print("HARDENING_V2_IPC_VERIFIED_60_60_AND_10_10_ADV_BLOCKED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

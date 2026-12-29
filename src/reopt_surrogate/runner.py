"""Ground-truth REopt.jl solver access: persistent Julia subprocess workers (default) or JuliaCall."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Protocol

from .env import load_env

load_env()  # before Julia starts, so workers get the API key

WORKER_JL = Path(__file__).parent / "julia" / "worker.jl"

SETUP_HELP = """\
REopt.jl (master) is required as ground truth. Setup:
  1. Install Julia (>=1.10; 1.13 OK):  winget install julialang.juliaup   (or https://julialang.org/downloads)
  2. Install REopt#master + HiGHS into the project env:
       julia julia/setup.jl
     (equivalent to: julia --project=julia -e 'using Pkg; Pkg.add(PackageSpec(name="REopt", rev="master")); Pkg.add(["HiGHS","JSON","JuMP"]); Pkg.precompile()')
  3. Optional env vars: JULIA (julia executable), REOPT_SURROGATE_JULIA_PROJECT (Julia project dir).
Then run:  reopt-surrogate check-env
"""


class Solver(Protocol):
    def solve(self, inputs: dict, timeout: float | None = None) -> dict: ...
    def close(self) -> None: ...


def julia_exe() -> str | None:
    return os.environ.get("JULIA") or shutil.which("julia")


def julia_project() -> Path:
    env = os.environ.get("REOPT_SURROGATE_JULIA_PROJECT")
    if env:
        return Path(env)
    for base in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (base / "julia" / "Project.toml").exists():
            return base / "julia"
    return Path.cwd() / "julia"


def check_env(start_worker: bool = True) -> dict[str, Any]:
    """Report Julia / REopt availability. Never raises."""
    proj = julia_project()
    info: dict[str, Any] = {"julia": None, "julia_version": None, "project": str(proj),
                            "project_exists": (proj / "Project.toml").exists(),
                            "nlr_api_key": bool(os.environ.get("NLR_DEVELOPER_API_KEY")
                                               or os.environ.get("NREL_DEVELOPER_API_KEY")),
                            "reopt_version": None, "reopt_rev": None, "reopt_master": None, "ok": False}
    exe = julia_exe()
    if not exe:
        info["error"] = "julia not found on PATH"
        return info
    info["julia"] = exe
    try:
        info["julia_version"] = subprocess.run([exe, "--version"], capture_output=True, text=True,
                                               timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        info["error"] = f"julia failed: {e}"
        return info
    if not info["project_exists"]:
        info["error"] = "Julia project not set up"
        return info
    if start_worker:
        try:
            w = JuliaWorker(startup_timeout=1800)
            info["reopt_version"], info["reopt_rev"] = w.reopt_version, w.reopt_rev
            info["reopt_master"] = bool(w.reopt_rev) and not w.reopt_rev.startswith("path:")
            w.close()
            info["ok"] = True
        except Exception as e:  # noqa: BLE001
            info["error"] = f"REopt worker failed to start: {e}"
    return info


class JuliaWorker:
    """One persistent Julia process running worker.jl (JSON lines protocol)."""

    def __init__(self, startup_timeout: float = 1800, project: Path | None = None):
        exe = julia_exe()
        if not exe:
            raise RuntimeError("julia not found on PATH.\n" + SETUP_HELP)
        proj = project or julia_project()
        self._lock = threading.Lock()
        self.proc = subprocess.Popen(
            [exe, f"--project={proj}", "-O1", "--startup-file=no", str(WORKER_JL)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )
        first = self._read(startup_timeout)
        if first is None or first.get("status") != "ready":
            self.close()
            raise RuntimeError("Julia worker failed to start (is REopt#master installed?)\n" + SETUP_HELP)
        self.reopt_version = first.get("reopt_version")
        self.reopt_rev = first.get("reopt_rev")

    def _read(self, timeout: float | None) -> dict | None:
        result: list[str | None] = []

        def target():
            result.append(self.proc.stdout.readline())

        t = threading.Thread(target=target, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive() or not result or not result[0]:
            return None
        try:
            return json.loads(result[0])
        except json.JSONDecodeError:
            return None

    def solve(self, inputs: dict, timeout: float | None = 900, time_limit: float = 180, mip_gap: float = 0.02) -> dict:
        req = {"id": str(time.time_ns()), "inputs": _plain(inputs), "time_limit": time_limit, "mip_gap": mip_gap}
        with self._lock:
            t0 = time.time()
            try:
                self.proc.stdin.write(json.dumps(req) + "\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                return {"status": "worker_died", "outputs": {}, "solve_s": 0.0}
            resp = self._read(timeout)
            if resp is None:
                self.close()
                return {"status": "timeout", "outputs": {}, "solve_s": time.time() - t0}
            return resp

    def alive(self) -> bool:
        return self.proc.poll() is None

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write('{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    self.proc.kill()
        except Exception:  # noqa: BLE001
            pass


class _Lease:
    """Solver handle from a SolverPool; close() returns the warm worker to the pool instead of quitting it."""

    def __init__(self, pool: "SolverPool", solver):
        self._pool, self._solver = pool, solver

    def solve(self, *a, **kw) -> dict:
        return self._solver.solve(*a, **kw)

    def close(self) -> None:
        if self._solver is not None:
            self._pool._release(self._solver)
            self._solver = None


class SolverPool:
    """Keeps started solver workers alive across jobs so the Julia/REopt startup cost is paid once."""

    def __init__(self, backend: str = "subprocess", max_idle: int = 8, idle_ttl: float | None = 1800):
        self.backend, self.max_idle, self.idle_ttl = backend, max_idle, idle_ttl
        self._idle: list[tuple[float, Any]] = []
        self._lock = threading.Lock()

    def _reap(self) -> None:
        now = time.time()
        keep = []
        for ts, s in self._idle:
            expired = self.idle_ttl is not None and now - ts > self.idle_ttl
            if expired or (hasattr(s, "alive") and not s.alive()):
                s.close()
            else:
                keep.append((ts, s))
        self._idle = keep

    def acquire(self) -> _Lease:
        with self._lock:
            self._reap()
            solver = self._idle.pop()[1] if self._idle else None
        return _Lease(self, solver if solver is not None else make_solver(self.backend))

    def _release(self, solver) -> None:
        with self._lock:
            if (hasattr(solver, "alive") and not solver.alive()) or len(self._idle) >= self.max_idle:
                solver.close()
            else:
                self._idle.append((time.time(), solver))

    def warm(self, n: int = 1) -> None:
        """Start n workers in the background so the first job doesn't wait for Julia."""
        def go():
            leases = []
            try:
                leases = [self.acquire() for _ in range(n)]
            finally:
                for lease in leases:
                    lease.close()
        threading.Thread(target=go, daemon=True).start()

    def idle_count(self) -> int:
        with self._lock:
            return len(self._idle)

    def shutdown(self) -> None:
        with self._lock:
            for _, s in self._idle:
                s.close()
            self._idle = []


class JuliaCallSolver:
    """Optional in-process backend via juliacall (pip install reopt-surrogate[juliacall])."""

    def __init__(self):
        from juliacall import Main as jl  # type: ignore

        jl.seval("import Pkg")
        jl.Pkg.activate(str(julia_project()))
        jl.seval("using JSON, JuMP, HiGHS, REopt, Logging")
        src = WORKER_JL.read_text().split("function main()")[0]
        src = src.replace("using JSON, JuMP, HiGHS, REopt, Logging, Pkg", "using Pkg")
        jl.seval("const OUT = stdout")
        jl.seval("begin\n" + src + "\nend")
        self.jl = jl

    def solve(self, inputs: dict, timeout: float | None = None, time_limit: float = 180, mip_gap: float = 0.02) -> dict:
        req = json.dumps({"inputs": _plain(inputs), "time_limit": time_limit, "mip_gap": mip_gap})
        out = self.jl.seval(f"JSON.json(solve(JSON.parse({json.dumps(req)})))")
        return json.loads(str(out))

    def close(self) -> None:
        pass


def _plain(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if hasattr(v, "item"):
            v = v.item()
        out[k] = v
    return out


def make_solver(backend: str = "subprocess") -> Solver:
    if backend == "mock":
        from .mock import MockSolver
        return MockSolver()  # type: ignore[return-value]
    if backend == "juliacall":
        return JuliaCallSolver()  # type: ignore[return-value]
    return JuliaWorker()  # type: ignore[return-value]

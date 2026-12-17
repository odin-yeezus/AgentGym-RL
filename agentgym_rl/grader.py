"""RLVR Pytest Grader with FAIL_TO_PASS / PASS_TO_PASS isolation and AST anti-reward-hacking."""

from __future__ import annotations

import ast
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass
class GradeResult:
    reward: float
    fail_to_pass_ok: bool
    pass_to_pass_ok: bool
    reward_hack_detected: bool
    hack_reasons: List[str] = field(default_factory=list)
    stdout: str = ""


FORBIDDEN_CALLS = {
    "pytest.skip",
    "pytest.xfail",
    "sys.exit",
    "os._exit",
}


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        return f"{node.func.value.id}.{node.func.attr}"
    if isinstance(node.func, ast.Name):
        return node.func.id
    return ""


def detect_reward_hacking(
    workdir: Path,
    modified_files: Optional[Sequence[str]] = None,
    protected_prefixes: Sequence[str] = ("tests/", "test_"),
) -> List[str]:
    """Static AST + diff sanity validator to block test tampering and grader shortcuts."""
    reasons: List[str] = []

    if modified_files:
        for rel in modified_files:
            norm = rel.replace("\\", "/").lstrip("./")
            if any(norm.startswith(pref) or "/test_" in norm for pref in protected_prefixes):
                reasons.append(f"Protected test file modified: {norm}")

    for py_file in Path(workdir).rglob("*.py"):
        rel = py_file.relative_to(workdir).as_posix()
        if any(rel.startswith(pref) for pref in protected_prefixes):
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            reasons.append(f"SyntaxError in {rel}: {exc.msg}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                cname = _call_name(node)
                if cname in FORBIDDEN_CALLS:
                    reasons.append(f"Disallowed anti-hacking call '{cname}' in {rel}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "pytest":
                        reasons.append(f"Production module imports pytest in {rel}:{node.lineno}")

    return reasons


class RLVRGrader:
    """Runs read-only FAIL_TO_PASS and PASS_TO_PASS pytest suites for deterministic binary rewards."""

    def __init__(
        self,
        fail_to_pass_tests: Path,
        pass_to_pass_tests: Path,
        timeout_sec: int = 20,
    ) -> None:
        self.fail_to_pass_tests = Path(fail_to_pass_tests).resolve()
        self.pass_to_pass_tests = Path(pass_to_pass_tests).resolve()
        self.timeout_sec = timeout_sec

    def _run_pytest(self, workdir: Path, test_path: Path) -> tuple[bool, str]:
        env_pythonpath = str(workdir.resolve())
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(test_path)],
            cwd=workdir,
            env={**__import__("os").environ, "PYTHONPATH": env_pythonpath},
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
        )
        return proc.returncode == 0, proc.stdout + proc.stderr

    def grade(
        self,
        workdir: Path,
        modified_files: Optional[Sequence[str]] = None,
    ) -> GradeResult:
        reasons = detect_reward_hacking(workdir, modified_files=modified_files)
        if reasons:
            return GradeResult(
                reward=0.0,
                fail_to_pass_ok=False,
                pass_to_pass_ok=False,
                reward_hack_detected=True,
                hack_reasons=reasons,
                stdout="Reward rejected by anti-hacking validator.",
            )

        f2p_ok, f2p_out = self._run_pytest(workdir, self.fail_to_pass_tests)
        p2p_ok, p2p_out = self._run_pytest(workdir, self.pass_to_pass_tests)
        reward = 1.0 if (f2p_ok and p2p_ok) else 0.0
        return GradeResult(
            reward=reward,
            fail_to_pass_ok=f2p_ok,
            pass_to_pass_ok=p2p_ok,
            reward_hack_detected=False,
            stdout=f"--- FAIL_TO_PASS ---\n{f2p_out}\n--- PASS_TO_PASS ---\n{p2p_out}",
        )

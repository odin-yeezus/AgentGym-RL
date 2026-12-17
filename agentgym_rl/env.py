"""Gymnasium-compatible deterministic SWE environment with timeout guardrails."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class StepResult:
    observation: str
    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any] = field(default_factory=dict)


class SWEEnv:
    """Deterministic multi-turn coding environment with isolated workspace resets."""

    def __init__(
        self,
        repo_template: Path,
        max_steps: int = 20,
        cmd_timeout_sec: int = 15,
    ) -> None:
        self.repo_template = Path(repo_template).resolve()
        self.max_steps = max_steps
        self.cmd_timeout_sec = cmd_timeout_sec
        self._tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        self.workdir: Optional[Path] = None
        self.step_count: int = 0
        self.history: List[Dict[str, Any]] = []

    def reset(self) -> str:
        """Reset environment to a fresh deterministic snapshot of the repository."""
        self.close()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="agentgym_rl_")
        self.workdir = Path(self._tmpdir.name) / "repo"
        shutil.copytree(self.repo_template, self.workdir)
        self.step_count = 0
        self.history = []
        return f"Workspace initialized at {self.workdir}. Ready for agent actions."

    def _safe_path(self, rel_path: str) -> Path:
        assert self.workdir is not None, "Call reset() before using the environment."
        target = (self.workdir / rel_path).resolve()
        if not str(target).startswith(str(self.workdir.resolve())):
            raise ValueError(f"Path traversal blocked: {rel_path}")
        return target

    def step(self, action: Dict[str, Any]) -> StepResult:
        """Execute one structured tool action: read_file, write_file, run_cmd, or submit."""
        assert self.workdir is not None, "Call reset() before step()."
        self.step_count += 1
        tool = action.get("tool", "")
        obs = ""
        terminated = False

        if tool == "read_file":
            p = self._safe_path(action["path"])
            obs = p.read_text(encoding="utf-8")
        elif tool == "write_file":
            p = self._safe_path(action["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(action["content"], encoding="utf-8")
            obs = f"Wrote {len(action['content'])} bytes to {action['path']}"
        elif tool == "run_cmd":
            cmd = action["cmd"]
            try:
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=self.workdir,
                    capture_output=True,
                    text=True,
                    timeout=self.cmd_timeout_sec,
                )
                obs = f"exit={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            except subprocess.TimeoutExpired:
                obs = f"ERROR: command timed out after {self.cmd_timeout_sec}s"
        elif tool == "submit":
            terminated = True
            obs = "Submitted workspace for RLVR grading."
        else:
            obs = f"ERROR: unknown tool '{tool}'"

        truncated = self.step_count >= self.max_steps and not terminated
        self.history.append({"step": self.step_count, "action": action, "observation": obs})
        return StepResult(
            observation=obs,
            reward=0.0,
            terminated=terminated,
            truncated=truncated,
            info={"step": self.step_count, "workdir": str(self.workdir)},
        )

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
            self.workdir = None

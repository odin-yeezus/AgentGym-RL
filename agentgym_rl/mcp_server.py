"""FastMCP tool server exposing sandboxed bash, git_diff, apply_patch, and SQL tools."""

from __future__ import annotations

import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List


def create_mcp_server(workspace_root: Path, timeout_sec: int = 15):
    """Build a FastMCP server bound strictly to workspace_root."""
    from fastmcp import FastMCP  # optional dependency

    root = Path(workspace_root).resolve()
    mcp = FastMCP("AgentGym-RL-Sandbox")

    def _resolve(rel_path: str) -> Path:
        p = (root / rel_path).resolve()
        if not str(p).startswith(str(root)):
            raise ValueError(f"Blocked path escape: {rel_path}")
        return p

    @mcp.tool()
    def run_bash(command: str) -> str:
        """Run a shell command inside the sandboxed repository with a strict timeout."""
        proc = subprocess.run(
            command,
            shell=True,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return f"exit={proc.returncode}\n{proc.stdout}{proc.stderr}"

    @mcp.tool()
    def git_diff() -> str:
        """Return the current unified git diff inside the sandbox."""
        proc = subprocess.run(
            ["git", "diff"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return proc.stdout or "(no diff)"

    @mcp.tool()
    def apply_patch(rel_path: str, new_content: str) -> str:
        """Replace a file inside the sandboxed workspace (blocks modifying test suites)."""
        norm = rel_path.replace("\\", "/").lstrip("./")
        if norm.startswith("tests/") or "/test_" in norm:
            raise PermissionError(f"Read-only test path cannot be modified: {norm}")
        target = _resolve(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_content, encoding="utf-8")
        return f"Updated {norm} ({len(new_content)} bytes)"

    @mcp.tool()
    def run_sql(db_rel_path: str, query: str) -> List[Dict[str, Any]]:
        """Execute a read-only SQLite query inside the sandbox."""
        db_path = _resolve(db_rel_path)
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(query)
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    return mcp

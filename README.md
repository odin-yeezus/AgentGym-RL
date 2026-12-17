# AgentGym-RL

**Containerized SWE & MCP Reinforcement Learning Environment Harness** for training and evaluating frontier coding agents with deterministic **RLVR (Reinforcement Learning with Verifiable Rewards)**, anti-reward-hacking validation, **Pass@k** calibration, and **GRPO / DPO / SFT** trajectory export.

## Architecture

```text
+-------------------+       FastMCP Tools        +----------------------------------+
|  Coding Agent     | <------------------------> |  Docker Non-Root Linux Sandbox   |
| (LLM / Rollout)   |  bash | git_diff | patch   |  - Pinned repo commit (reset)    |
+-------------------+          | sql             |  - CPU/RAM/timeout guardrails    |
         |                                       +----------------------------------+
         v                                                        |
+-------------------+      Read-Only Grader Mount                 v
| Trajectory Logger | <--------------------------------- +--------------------------+
| - Pass@k / Pass^k |                                    | RLVR Pytest Grader       |
| - GRPO/DPO/SFT    |                                    | - FAIL_TO_PASS tests     |
|   JSONL export    |                                    | - PASS_TO_PASS tests     |
+-------------------+                                    | - AST/Diff anti-hacking  |
                                                         +--------------------------+
```

## Key Features
- **Gymnasium-Style `SWEEnv` (`agentgym_rl/env.py`):** Deterministic `reset()` / `step()` API over brownfield repositories with clean workspace snapshots and execution timeouts.
- **FastMCP Tool Server (`agentgym_rl/mcp_server.py`):** Exposes sandboxed `run_bash`, `git_diff`, `apply_patch`, and `run_sql` tools with path-traversal protection.
- **Verifiable Reward Grader & Anti-Reward-Hacking (`agentgym_rl/grader.py`):** Evaluates isolated `FAIL_TO_PASS` and `PASS_TO_PASS` `pytest` suites and runs AST/diff sanity checks to reject test-file tampering, `pytest.skip` injections, or `sys.exit(0)` shortcuts.
- **Pass@k Calibration & Post-Training Export (`agentgym_rl/rollout.py`):** Computes unbiased `Pass@k` across multi-rollout trajectories and exports preference pairs (DPO), grouped rollouts (GRPO), and golden traces (SFT) to JSONL.

## Quickstart

```bash
pip install -r requirements.txt
pytest -v
```

### Build Non-Root Docker Sandbox
```bash
docker build -t agentgym-rl-sandbox:latest .
docker run --rm --read-only --network=none --cpus=2 --memory=2g agentgym-rl-sandbox:latest
```

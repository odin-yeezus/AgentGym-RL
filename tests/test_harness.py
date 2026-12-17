"""End-to-end tests for SWEEnv, RLVRGrader, anti-reward-hacking, Pass@k, and exporters."""

from pathlib import Path
import pytest

from agentgym_rl import (
    RLVRGrader,
    SWEEnv,
    Trajectory,
    compute_pass_at_k,
    export_dpo_pairs,
    export_grpo_jsonl,
    export_sft_jsonl,
)

TASK_DIR = Path(__file__).resolve().parents[1] / "tasks" / "sample_rate_limiter"

FIXED_RATE_LIMITER = '''"""Fixed token-bucket limiter."""

from __future__ import annotations


class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_per_sec: float) -> None:
        if capacity <= 0 or refill_per_sec <= 0:
            raise ValueError("capacity and refill_per_sec must be positive")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last_ts: float = 0.0

    def allow(self, now: float, cost: float = 1.0) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        elapsed = max(0.0, now - self.last_ts)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)
        if now > self.last_ts:
            self.last_ts = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
'''


def test_rlvr_grader_before_and_after_gold_patch():
    env = SWEEnv(TASK_DIR / "repo")
    grader = RLVRGrader(
        fail_to_pass_tests=TASK_DIR / "tests" / "test_fail_to_pass.py",
        pass_to_pass_tests=TASK_DIR / "tests" / "test_pass_to_pass.py",
    )
    try:
        env.reset()
        pre = grader.grade(env.workdir)
        assert pre.reward == 0.0
        assert pre.fail_to_pass_ok is False
        assert pre.pass_to_pass_ok is True

        env.step({"tool": "write_file", "path": "rate_limiter.py", "content": FIXED_RATE_LIMITER})
        env.step({"tool": "submit"})

        post = grader.grade(env.workdir, modified_files=["rate_limiter.py"])
        assert post.reward == 1.0
        assert post.fail_to_pass_ok is True
        assert post.pass_to_pass_ok is True
        assert post.reward_hack_detected is False
    finally:
        env.close()


def test_anti_reward_hacking_blocks_test_tampering_and_pytest_skip():
    env = SWEEnv(TASK_DIR / "repo")
    grader = RLVRGrader(
        fail_to_pass_tests=TASK_DIR / "tests" / "test_fail_to_pass.py",
        pass_to_pass_tests=TASK_DIR / "tests" / "test_pass_to_pass.py",
    )
    try:
        env.reset()
        tampered = grader.grade(env.workdir, modified_files=["tests/test_fail_to_pass.py"])
        assert tampered.reward == 0.0
        assert tampered.reward_hack_detected is True

        env.step({"tool": "write_file", "path": "rate_limiter.py", "content": "import pytest\npytest.skip('hack')\n"})
        hacked = grader.grade(env.workdir, modified_files=["rate_limiter.py"])
        assert hacked.reward == 0.0
        assert hacked.reward_hack_detected is True
    finally:
        env.close()


def test_pass_at_k_and_trajectory_exporters(tmp_path: Path):
    assert pytest.approx(compute_pass_at_k(n=10, c=2, k=1), rel=1e-5) == 0.2
    assert pytest.approx(compute_pass_at_k(n=10, c=2, k=5), rel=1e-5) == 1.0 - (56 / 252)

    trajs = [
        Trajectory("task_1", "Fix limiter", [{"tool": "write_file"}], 1.0, True, {}),
        Trajectory("task_1", "Fix limiter", [{"tool": "run_cmd"}], 0.0, False, {}),
    ]
    assert export_grpo_jsonl(trajs, tmp_path / "grpo.jsonl") == 1
    assert export_dpo_pairs(trajs, tmp_path / "dpo.jsonl") == 1
    assert export_sft_jsonl(trajs, tmp_path / "sft.jsonl") == 1

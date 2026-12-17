"""Multi-rollout Pass@k calibration and GRPO / DPO / SFT JSONL trajectory exporters."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


@dataclass
class Trajectory:
    task_id: str
    prompt: str
    steps: List[Dict[str, Any]]
    reward: float
    passed: bool
    metadata: Dict[str, Any]


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) Pass@k estimator: 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0 or k > n:
        raise ValueError(f"Invalid Pass@k params: n={n}, c={c}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def export_grpo_jsonl(trajectories: Sequence[Trajectory], out_path: Path) -> int:
    """Export grouped rollouts per task with group-relative advantages for GRPO."""
    by_task: Dict[str, List[Trajectory]] = {}
    for t in trajectories:
        by_task.setdefault(t.task_id, []).append(t)

    rows = []
    for task_id, group in by_task.items():
        mean_r = sum(t.reward for t in group) / len(group)
        var = sum((t.reward - mean_r) ** 2 for t in group) / len(group)
        std_r = math.sqrt(var) if var > 0 else 1.0
        rows.append(
            {
                "task_id": task_id,
                "prompt": group[0].prompt,
                "rollouts": [
                    {
                        **asdict(t),
                        "advantage": round((t.reward - mean_r) / std_r, 6),
                    }
                    for t in group
                ],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return len(rows)


def export_dpo_pairs(trajectories: Sequence[Trajectory], out_path: Path) -> int:
    """Export (chosen, rejected) preference pairs per task for DPO post-training."""
    by_task: Dict[str, List[Trajectory]] = {}
    for t in trajectories:
        by_task.setdefault(t.task_id, []).append(t)

    count = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for task_id, group in by_task.items():
            wins = [t for t in group if t.passed]
            losses = [t for t in group if not t.passed]
            for w in wins:
                for l in losses:
                    f.write(
                        json.dumps(
                            {
                                "task_id": task_id,
                                "prompt": w.prompt,
                                "chosen": w.steps,
                                "rejected": l.steps,
                            }
                        )
                        + "\n"
                    )
                    count += 1
    return count


def export_sft_jsonl(trajectories: Iterable[Trajectory], out_path: Path) -> int:
    """Export only verified passing trajectories (rejection-sampled SFT)."""
    count = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for t in trajectories:
            if t.passed:
                f.write(
                    json.dumps(
                        {
                            "task_id": t.task_id,
                            "prompt": t.prompt,
                            "completion": t.steps,
                        }
                    )
                    + "\n"
                )
                count += 1
    return count

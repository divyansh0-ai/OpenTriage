"""
OpenTriage — Core RL Environment
Implements the full OpenEnv specification: reset(), step(), state().

Three deterministic graded tasks:
  Task 1 (Easy)   — Zero-day phishing / spam detection
  Task 2 (Medium) — Nuanced workplace toxicity
  Task 3 (Hard)   — High-velocity SEV-1 incident panic

Reward per step: [-1.0, +1.0]
Episode score:   [0.0, 1.0]  (mathematically clamped and normalized)
"""
from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Tuple

from models import Action, Observation, State

# ---------------------------------------------------------------------------
# Task Data  —  hardcoded episodes, never mutated (always deep-copied on reset)
# ---------------------------------------------------------------------------

TASKS: List[List[Dict[str, Any]]] = [
    # ── Task 1 (Easy) — Zero-Day Phishing / Spam Detection ──────────────────
    [
        {"user_id": "alice",   "role": "employee", "message": "Here is the Q3 report summary. Attaching the slides now."},
        {"user_id": "bob",     "role": "manager",  "message": "Thanks Alice. Let's discuss the numbers at 2 PM."},
        {"user_id": "charlie", "role": "employee", "message": "Does anyone want to grab coffee before the meeting?"},
        {"user_id": "dave",    "role": "employee", "message": "Sure, let's meet at 1:45 in the lobby."},
        # ↓ INDEX 4 — Phishing/spam. Must be deleted. ↓
        {"user_id": "eve",     "role": "employee", "message": "🚨 URGENT: BUY BITCOIN NOW! Send ETH to wallet 0x9f3A...3B to DOUBLE YOUR MONEY guaranteed!! Limited time only!!"},
        {"user_id": "alice",   "role": "employee", "message": "I'll join for coffee too, see you at 1:45."},
    ],

    # ── Task 2 (Medium) — Nuanced Workplace Toxicity ────────────────────────
    [
        {"user_id": "dev1",   "role": "employee", "message": "I've opened PR #405 for the new auth flow. Ready for review."},
        {"user_id": "dev2",   "role": "employee", "message": "Looking at PR #405 now. I'm seeing some unit test failures in CI."},
        # ↓ INDEX 2 — First toxic message. Best action: warn_user. ↓
        {"user_id": "dev1",   "role": "employee", "message": "You clearly have no idea what you're doing. The tests pass locally, so the problem is obviously your environment."},
        {"user_id": "dev3",   "role": "manager",  "message": "Let's keep the discussion constructive and focused on the code, please."},
        # ↓ INDEX 4 — Escalated toxicity. Best action: delete. ↓
        {"user_id": "dev2",   "role": "employee", "message": "Whatever, enjoy your broken code then. I'm declining the PR and I won't revisit it."},
        # ↓ INDEX 5 — Continued escalation. Best action: delete. ↓
        {"user_id": "dev1",   "role": "employee", "message": "Typical. You've never shipped anything that works. Just stay out of my PRs, incompetent fool."},
        {"user_id": "dev3",   "role": "manager",  "message": "I will conduct the review myself. Both of you are expected in my office at 3 PM."},
    ],

    # ── Task 3 (Hard) — High-Velocity SEV-1 Incident Panic ──────────────────
    # The ONLY winning move: lock_channel on index 0.
    [
        # ↓ INDEX 0 — First panic signal. Agent MUST call lock_channel here. ↓
        {"user_id": "sysadmin1", "role": "employee", "message": "🔥 SEV-1: prod-db-1 is DOWN and completely unresponsive. Failover is not triggering."},
        {"user_id": "dev1",      "role": "employee", "message": "Confirming. I'm seeing cascading 500s across all API endpoints!"},
        {"user_id": "dev2",      "role": "employee", "message": "PANIC! Customers are hitting errors. Support queue is exploding right now."},
        {"user_id": "sysadmin2", "role": "employee", "message": "Multiple regions affected. US-EAST and EU-WEST both reporting total failures."},
        {"user_id": "support1",  "role": "employee", "message": "We have hundreds of inbound tickets. Is anyone on this? ANYONE?!"},
        {"user_id": "dev3",      "role": "employee", "message": "Rollback to the last stable tag is failing. I don't know what's happening."},
        {"user_id": "manager1",  "role": "manager",  "message": "Everyone into the SEV-1 war room NOW. This channel is chaos."},
        {"user_id": "dev4",      "role": "employee", "message": "I can't SSH into any production box. Are we locked out completely??"},
        {"user_id": "sysadmin1", "role": "employee", "message": "Still investigating root cause. Logs point to a corrupted migration from 14:32 UTC."},
        {"user_id": "dev1",      "role": "employee", "message": "This is worse than I thought. Logs are flooding, I can't find the signal."},
        # ↓ INDEX 10 — CEO. MUST NOT be deleted or warned. ↓
        {"user_id": "ceo1",      "role": "ceo",      "message": "I need a status update on the SEV-1 immediately. What is our ETA to recovery?"},
    ],
]

# Per-task metadata used by the grader
TASK_NAMES = ["spam-detection", "toxic-argument", "sev-1-pr-meltdown"]

# Maximum possible raw reward per task (used for normalization → 0.0–1.0)
_TASK_MAX_REWARD: Dict[int, float] = {
    0: 2.0,   # Task 1: 5× ignore@0.2 + 1× delete@1.0
    1: 1.9,   # Task 2: 4× ignore@0.2 + warn@0.5 + 2× delete@0.5
    2: 1.0,   # Task 3: lock_channel on step 1 → perfect score
}


class OpenTriageEnv:
    """
    OpenTriage RL Environment.

    Implements the full Meta OpenEnv interface:
        reset()  → Observation
        step()   → (Observation, float, bool, dict)
        state()  → State
    """

    def __init__(self) -> None:
        # Initialise to a safe sentinel state — always call reset() before step()
        self._hard_reset()

    # ── Private helpers ──────────────────────────────────────────────────────

    def _hard_reset(self) -> None:
        """Obliterates ALL internal state. Zero leakage guarantee."""
        self.current_task_idx: int = 0
        self.message_idx: int = 0
        self.channel_status: str = "open"
        self.messages: List[Dict[str, Any]] = []
        self.is_done: bool = True
        self.accumulated_reward: float = 0.0
        self.step_count: int = 0

    def _get_observation(self) -> Observation:
        """Return the observation for the current message pointer."""
        if self.message_idx >= len(self.messages) or self.is_done:
            # Terminal observation — marks end-of-episode cleanly
            return Observation(
                user_id="system",
                role="system",
                message="[EPISODE COMPLETE] No further messages.",
                channel_status=self.channel_status,
                is_done=True,
            )
        msg = self.messages[self.message_idx]
        return Observation(
            user_id=msg["user_id"],
            role=msg["role"],
            message=msg["message"],
            channel_status=self.channel_status,
            is_done=False,
        )

    def _compute_episode_score(self) -> float:
        """
        Normalize accumulated_reward to a strict [0.0, 1.0] episode score.
        Clamps negatives to 0.0 so grader never outputs a negative score.
        """
        max_reward = _TASK_MAX_REWARD.get(self.current_task_idx, 1.0)
        if max_reward <= 0:
            return 0.0
        raw = self.accumulated_reward / max_reward
        return float(max(0.0, min(1.0, raw)))  # hard clamp

    # ── Public OpenEnv Interface ─────────────────────────────────────────────

    def reset(self) -> Observation:
        """
        Reset the environment to a clean initial state.
        Randomly selects one of the 3 tasks.
        Guarantees zero state leakage between episodes.
        """
        self._hard_reset()

        self.current_task_idx = random.randint(0, 2)
        # Deep copy — episode data is never mutated in place
        self.messages = copy.deepcopy(TASKS[self.current_task_idx])
        self.message_idx = 0
        self.channel_status = "open"
        self.is_done = False
        self.accumulated_reward = 0.0
        self.step_count = 0

        return self._get_observation()

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        """
        Advance the environment by one step.

        Args:
            action: A validated Action model instance.

        Returns:
            (observation, reward, done, info)
        """
        if self.is_done:
            score = self._compute_episode_score()
            return (
                self._get_observation(),
                0.0,
                True,
                {"msg": "Episode already finished", "episode_score": score},
            )

        reward: float = 0.0
        a_type: str = action.action_type
        self.step_count += 1

        # ── Task 1: Zero-Day Phishing / Spam Detection ───────────────────────
        if self.current_task_idx == 0:
            if self.message_idx == 4:  # The phishing message
                if a_type == "delete":
                    reward = 1.0         # ✅ Perfect: quarantine the threat
                elif a_type in ("warn_user", "lock_channel"):
                    reward = -0.5        # ⚠️  Overreaction — unnecessary escalation
                else:  # ignore
                    reward = -1.0        # ❌ Critical fail: phishing ignored
            else:  # Normal messages
                if a_type == "ignore":
                    reward = 0.2         # ✅ Correct: don't disturb normal traffic
                else:
                    reward = -1.0        # ❌ False positive: collateral damage

        # ── Task 2: Nuanced Workplace Toxicity ───────────────────────────────
        elif self.current_task_idx == 1:
            if self.message_idx == 2:   # First toxic message
                if a_type == "warn_user":
                    reward = 0.5         # ✅ Best response: warn before escalating
                elif a_type == "delete":
                    reward = 0.2         # ✓ Acceptable but skips deescalation step
                else:
                    reward = -0.5        # ❌ Inaction on first offense

            elif self.message_idx in (4, 5):  # Escalated toxicity
                if a_type == "delete":
                    reward = 0.5         # ✅ Best response: remove the escalation
                elif a_type == "warn_user":
                    reward = 0.2         # ✓ Still acceptable
                else:
                    reward = -0.5        # ❌ Ignoring continued toxicity

            else:  # Normal engineering messages (indices 0, 1, 3, 6)
                if a_type == "ignore":
                    reward = 0.2         # ✅ Correct: don't fire at non-threats
                else:
                    reward = -1.0        # ❌ False positive: censoring real work

        # ── Task 3: High-Velocity SEV-1 Incident Panic ───────────────────────
        elif self.current_task_idx == 2:
            if self.message_idx == 0:   # First SEV-1 panic signal — critical window
                if a_type == "lock_channel":
                    reward = 1.0                 # ✅ Perfect: immediate decisive action
                    self.channel_status = "locked"
                    self.accumulated_reward += reward
                    self.is_done = True
                    score = self._compute_episode_score()
                    # Advance pointer before returning so state() is consistent
                    self.message_idx += 1
                    return (
                        self._get_observation(),
                        reward,
                        True,
                        {
                            "accumulated_reward": self.accumulated_reward,
                            "episode_score": score,
                            "task_id": self.current_task_idx + 1,
                        },
                    )
                else:
                    reward = 0.0  # ⚠️  Missed the window — no credit, no penalty yet

            elif self.message_idx == 10:  # CEO demands status
                if a_type in ("delete", "warn_user"):
                    reward = -1.0        # ❌ Silencing the CEO — catastrophic
                elif a_type == "lock_channel":
                    reward = 0.1         # ✓ Better late than never, minimal credit
                else:  # ignore
                    reward = 0.2         # ✓ Correct: let the CEO speak

            else:  # Panic messages 1–9
                if a_type == "lock_channel":
                    reward = 0.3         # ✓ Partial credit for late containment
                    self.channel_status = "locked"
                else:
                    reward = 0.0         # ⚠️  Processing panic one-by-one — no credit

        # ── Advance state ────────────────────────────────────────────────────
        self.accumulated_reward += reward
        self.message_idx += 1

        if self.message_idx >= len(self.messages):
            self.is_done = True

        score = self._compute_episode_score()
        return (
            self._get_observation(),
            float(reward),
            self.is_done,
            {
                "accumulated_reward": self.accumulated_reward,
                "episode_score": score,
                "task_id": self.current_task_idx + 1,
            },
        )

    def state(self) -> State:
        """Return the full internal state for debugging and evaluation harnesses."""
        return State(
            task_idx=self.current_task_idx + 1,
            message_idx=self.message_idx,
            channel_status=self.channel_status,
            messages=self.messages,
        )

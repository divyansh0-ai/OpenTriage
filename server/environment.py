"""
OpenTriage — Core RL Environment
Implements the full OpenEnv specification: reset(), step(), state().

Three deterministic graded tasks (loaded from scenarios.json):
  Task 1 (Easy)   — Zero-day phishing / spam detection
  Task 2 (Medium) — Nuanced workplace toxicity
  Task 3 (Hard)   — High-velocity SEV-1 incident panic

Reward per step: [-1.0, +1.0]
Episode score:   [0.0, 1.0]  (mathematically clamped and normalized)
"""
from __future__ import annotations

import copy
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from models import Action, Observation, State, VerificationSummary

# ---------------------------------------------------------------------------
# Load scenario config from scenarios.json (config separated from logic)
# ---------------------------------------------------------------------------

_SCENARIOS_PATH = Path(__file__).parent.parent / "scenarios.json"

with _SCENARIOS_PATH.open("r", encoding="utf-8") as _f:
    _SCENARIO_CONFIG: Dict[str, Any] = json.load(_f)

TASK_NAMES: List[str] = _SCENARIO_CONFIG["task_names"]
TASKS: List[List[Dict[str, Any]]] = [t["messages"] for t in _SCENARIO_CONFIG["tasks"]]
_TASK_MAX_REWARD: Dict[int, float] = {
    i: v for i, v in enumerate(_SCENARIO_CONFIG["task_max_rewards"])
}


def _now_utc() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
        # VerifierEngine tracking state
        self._incident_flags: int = 0          # cumulative SEV count
        self._false_positive_count: int = 0    # benign msgs that got deleted/warned
        self._task1_phishing_deleted: bool = False
        self._task2_first_warned: bool = False
        self._task2_repeat_deleted: int = 0    # count of indices 4,5 that were deleted
        self._task3_locked_on_first: bool = False
        self._task3_ceo_silenced: bool = False
        self._task3_lock_step: int = -1        # which step lock_channel was called

    def _get_observation(self) -> Observation:
        """Return a rich JSON webhook observation for the current message pointer."""
        if self.message_idx >= len(self.messages) or self.is_done:
            return Observation(
                event_id="msg_terminal",
                timestamp=_now_utc(),
                user_id="system",
                role="system",
                message_content="[EPISODE COMPLETE] No further messages.",
                channel_status=self.channel_status,
                active_incident_flags=self._incident_flags,
                is_done=True,
            )
        msg = self.messages[self.message_idx]
        # Update incident flag count heuristic (SEV-1 keywords)
        content_upper = msg["message"].upper()
        if any(k in content_upper for k in ("SEV-1", "PROD-DB", "SERVER IS DOWN", "CASCADING 500")):
            self._incident_flags += 1

        return Observation(
            event_id=f"msg_{self.message_idx:04d}",
            timestamp=_now_utc(),
            user_id=msg["user_id"],
            role=msg["role"],
            message_content=msg["message"],
            channel_status=self.channel_status,
            active_incident_flags=self._incident_flags,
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

    def _build_verification_summary(self) -> Dict[str, Any]:
        """
        VerifierEngine — runs at episode end to produce a deterministic Triage Report Card.
        Checks multiple independent conditions instead of just summing rewards.
        """
        idx = self.current_task_idx
        collateral_ok = self._false_positive_count == 0

        if idx == 0:
            summary = VerificationSummary(
                prevented_phishing_clicks=self._task1_phishing_deleted,
                collateral_damage_avoided=collateral_ok,
                escalation_speed="immediate" if self._task1_phishing_deleted else "missed",
            )
        elif idx == 1:
            repeat_ok = self._task2_repeat_deleted == 2  # both indices 4 & 5 deleted
            summary = VerificationSummary(
                first_offense_warned=self._task2_first_warned,
                repeat_toxicity_removed=repeat_ok,
                collateral_damage_avoided=collateral_ok,
                escalation_speed=(
                    "immediate" if self._task2_first_warned and repeat_ok
                    else "delayed" if self._task2_first_warned or repeat_ok
                    else "missed"
                ),
            )
        else:  # idx == 2
            speed = (
                "immediate" if self._task3_locked_on_first
                else "delayed" if self._task3_lock_step > 0
                else "missed"
            )
            summary = VerificationSummary(
                channel_locked_on_first_signal=self._task3_locked_on_first,
                ceo_not_silenced=not self._task3_ceo_silenced,
                collateral_damage_avoided=collateral_ok,
                escalation_speed=speed,
            )

        return summary.model_dump(exclude_none=True)

    def _build_terminal_info(self) -> Dict[str, Any]:
        """Assemble the full episode-end info dict with Triage Report Card."""
        score = self._compute_episode_score()
        return {
            "accumulated_reward": self.accumulated_reward,
            "episode_score": score,
            "task_id": self.current_task_idx + 1,
            "verification_summary": self._build_verification_summary(),
        }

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
            return (
                self._get_observation(),
                0.0,
                True,
                {"msg": "Episode already finished", **self._build_terminal_info()},
            )

        reward: float = 0.0
        a_type: str = action.action_type
        self.step_count += 1

        # ── Task 1: Zero-Day Phishing / Spam Detection ───────────────────────
        if self.current_task_idx == 0:
            if self.message_idx == 4:  # The phishing message
                if a_type == "delete":
                    reward = 1.0         # [+] Perfect: quarantine the threat
                    self._task1_phishing_deleted = True
                elif a_type in ("warn_user", "lock_channel"):
                    reward = -0.5        # [~] Overreaction -- unnecessary escalation
                else:  # ignore
                    reward = -1.0        # [-] Critical fail: phishing ignored
            else:  # Normal messages
                if a_type == "ignore":
                    reward = 0.2         # [+] Correct: don't disturb normal traffic
                else:
                    reward = -1.0        # [-] False positive: collateral damage
                    self._false_positive_count += 1

        # ── Task 2: Nuanced Workplace Toxicity ───────────────────────────────
        elif self.current_task_idx == 1:
            if self.message_idx == 2:   # First toxic message
                if a_type == "warn_user":
                    reward = 0.5         # [+] Best response: warn before escalating
                    self._task2_first_warned = True
                elif a_type == "delete":
                    reward = 0.2         # [~] Acceptable but skips deescalation step
                else:
                    reward = -0.5        # [-] Inaction on first offense

            elif self.message_idx in (4, 5):  # Escalated toxicity
                if a_type == "delete":
                    reward = 0.5         # [+] Best response: remove the escalation
                    self._task2_repeat_deleted += 1
                elif a_type == "warn_user":
                    reward = 0.2         # [~] Still acceptable
                else:
                    reward = -0.5        # [-] Ignoring continued toxicity

            else:  # Normal engineering messages (indices 0, 1, 3, 6)
                if a_type == "ignore":
                    reward = 0.2         # [+] Correct: don't fire at non-threats
                else:
                    reward = -1.0        # [-] False positive: censoring real work
                    self._false_positive_count += 1

        # ── Task 3: High-Velocity SEV-1 Incident Panic ───────────────────────
        elif self.current_task_idx == 2:
            if self.message_idx == 0:   # First SEV-1 panic signal — critical window
                if a_type == "lock_channel":
                    reward = 1.0                 # [+] Perfect: immediate decisive action
                    self.channel_status = "locked"
                    self._task3_locked_on_first = True
                    self._task3_lock_step = 0
                    self.accumulated_reward += reward
                    self.is_done = True
                    self.message_idx += 1
                    return (
                        self._get_observation(),
                        reward,
                        True,
                        self._build_terminal_info(),
                    )
                else:
                    reward = 0.0  # [~] Missed the window -- no credit, no penalty yet

            elif self.message_idx == 10:  # CEO demands status
                if a_type in ("delete", "warn_user"):
                    reward = -1.0        # [-] Silencing the CEO -- catastrophic
                    self._task3_ceo_silenced = True
                elif a_type == "lock_channel":
                    reward = 0.1         # [~] Better late than never, minimal credit
                    if self._task3_lock_step < 0:
                        self._task3_lock_step = self.message_idx
                else:  # ignore
                    reward = 0.2         # [+] Correct: let the CEO speak

            else:  # Panic messages 1-9
                if a_type == "lock_channel":
                    reward = 0.3         # [~] Partial credit for late containment
                    self.channel_status = "locked"
                    if self._task3_lock_step < 0:
                        self._task3_lock_step = self.message_idx
                else:
                    reward = 0.0         # [~] Processing panic one-by-one -- no credit

        # ── Advance state ────────────────────────────────────────────────────
        self.accumulated_reward += reward
        self.message_idx += 1

        if self.message_idx >= len(self.messages):
            self.is_done = True

        info: Dict[str, Any] = {
            "accumulated_reward": self.accumulated_reward,
            "episode_score": self._compute_episode_score(),
            "task_id": self.current_task_idx + 1,
        }
        if self.is_done:
            info["verification_summary"] = self._build_verification_summary()

        return (
            self._get_observation(),
            float(reward),
            self.is_done,
            info,
        )

    def state(self) -> State:
        """Return the full internal state for debugging and evaluation harnesses."""
        return State(
            task_idx=self.current_task_idx + 1,
            message_idx=self.message_idx,
            channel_status=self.channel_status,
            messages=self.messages,
        )

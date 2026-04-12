"""
OpenTriage — Pydantic Models
Strict OpenEnv-compliant typed models for Observation, Action, State, and StepResult.
Any invalid action_type will raise a hard ValidationError — no silent fallbacks.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Action Space
# ---------------------------------------------------------------------------

ActionType = Literal["ignore", "delete", "warn_user", "lock_channel"]


class Action(BaseModel):
    """
    The agent's discrete action for a single triage step.
    Requires a strict audit trail: action, reasoning, and confidence.
    """
    action_type: ActionType = Field(
        ...,
        description="Must be one of: 'ignore', 'delete', 'warn_user', 'lock_channel'."
    )
    reasoning: str = Field(
        ...,
        description="A 1-2 sentence explanation of WHY this action was chosen based on Trust & Safety guidelines. Required for auditor logs."
    )
    confidence_score: float = Field(
        ...,
        description="The agent's confidence in this action, from 0.0 to 1.0."
    )

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Observation Space
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    """
    A rich JSON webhook payload emitted at each environment step.
    Simulates a real enterprise Slack/Teams event object for LLM consumption.
    """

    event_id: str = Field(..., description="Unique message event identifier (e.g. 'msg_0004').")
    timestamp: str = Field(..., description="ISO-8601 UTC timestamp of the message event.")
    user_id: str = Field(..., description="Unique identifier of the message sender.")
    role: Literal["employee", "manager", "ceo", "system"] = Field(
        ..., description="Organizational role of the sender."
    )
    message_content: str = Field(..., description="The raw text content of the message.")
    channel_status: Literal["open", "locked"] = Field(
        ..., description="Current operational status of the channel."
    )
    active_incident_flags: int = Field(
        ..., description="Count of active SEV-level incident signals seen so far in this episode."
    )
    is_done: bool = Field(
        ..., description="Whether the current episode has reached a terminal state."
    )

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Step Result
# ---------------------------------------------------------------------------

class StepResult(BaseModel):
    """
    The complete return value from a single environment step.
    Follows the standard (obs, reward, done, info) RL contract.
    """

    observation: Observation
    reward: float = Field(..., description="Reward for the most recent action. Range: [-1.0, +1.0].")
    done: bool = Field(..., description="Whether the episode has terminated after this step.")
    info: Dict[str, Any] = Field(
        default_factory=dict,
        description="Auxiliary diagnostics: accumulated_reward, task_id, episode_score.",
    )

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Verification Summary  —  Episode-end Triage Report Card
# ---------------------------------------------------------------------------

class VerificationSummary(BaseModel):
    """
    Deterministic post-episode report card produced by the VerifierEngine.
    Returned inside info['verification_summary'] when done=True.
    """

    # Task 1 checks
    prevented_phishing_clicks: Optional[bool] = Field(
        None, description="True if the phishing/spam message was successfully deleted."
    )
    # Task 2 checks
    first_offense_warned: Optional[bool] = Field(
        None, description="True if the first toxic message triggered a warn_user action."
    )
    repeat_toxicity_removed: Optional[bool] = Field(
        None, description="True if all escalated toxic messages were deleted."
    )
    # Task 3 checks
    channel_locked_on_first_signal: Optional[bool] = Field(
        None, description="True if lock_channel was called on the very first SEV-1 message."
    )
    ceo_not_silenced: Optional[bool] = Field(
        None, description="True if no delete or warn_user action was taken against a CEO message."
    )
    # Shared checks
    collateral_damage_avoided: Optional[bool] = Field(
        None, description="True if no false-positive deletions were applied to benign messages."
    )
    escalation_speed: Optional[str] = Field(
        None, description="'immediate' | 'delayed' | 'missed' — how quickly the agent escalated the critical event."
    )

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Full Environment State
# ---------------------------------------------------------------------------

class State(BaseModel):
    """
    Full internal state of the environment. Returned by GET /state.
    Useful for debugging, visualization, and evaluation harnesses.
    """

    task_idx: int = Field(..., description="1-indexed task identifier (1=Easy, 2=Medium, 3=Hard).")
    message_idx: int = Field(..., description="Current position in the message queue (0-indexed).")
    channel_status: Literal["open", "locked"] = Field(
        ..., description="Current channel lock status."
    )
    messages: List[Dict[str, Any]] = Field(
        ..., description="Full list of messages in the current episode."
    )

    model_config = ConfigDict(extra="forbid")

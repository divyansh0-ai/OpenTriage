"""
OpenTriage — Pydantic Models
Strict OpenEnv-compliant typed models for Observation, Action, State, and StepResult.
Any invalid action_type will raise a hard ValidationError — no silent fallbacks.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Action Space
# ---------------------------------------------------------------------------

ActionType = Literal["ignore", "delete", "warn_user", "lock_channel"]


class Action(BaseModel):
    """
    The agent's discrete action for a single triage step.

    Exactly one of four actions must be provided.
    Any other value raises a hard ValidationError (extra='forbid' + Literal).
    """

    action_type: ActionType = Field(
        ...,
        description=(
            "The moderation action to take on the current message. "
            "Must be one of: 'ignore', 'delete', 'warn_user', 'lock_channel'."
        ),
    )

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Observation Space
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    """
    A single message observation emitted by the environment at each step.
    Represents one message flowing through the monitored enterprise channel.
    """

    user_id: str = Field(..., description="Unique identifier of the message sender.")
    role: Literal["employee", "manager", "ceo", "system"] = Field(
        ..., description="Organizational role of the sender."
    )
    message: str = Field(..., description="The raw text content of the message.")
    channel_status: Literal["open", "locked"] = Field(
        ..., description="Current operational status of the channel."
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

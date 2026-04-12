"""
Inference Script — OpenTriage
===================================
MANDATORY
- Before submitting, ensure the following variables are defined in your environment configuration:
    API_BASE_URL     The API endpoint for the LLM.
    MODEL_NAME       The model identifier to use for inference.
    HF_TOKEN         Your Hugging Face / API key.

- Defaults are set for API_BASE_URL and MODEL_NAME
  (and should reflect your active inference setup):
    API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
    MODEL_NAME   = os.getenv("MODEL_NAME",   "meta-llama/Meta-Llama-3-70B-Instruct")

- The inference script must be named `inference.py` and placed in the root directory.
- Participants must use the OpenAI client for all LLM calls using the above variables.

STDOUT FORMAT
- The script must emit exactly three line types to stdout, in this order:

    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

  Rules:
    - One [START] line at episode begin.
    - One [STEP] line per step, immediately after env.step() returns.
    - One [END] line after env.close(), always emitted (even on exception).
    - reward and rewards are formatted to 2 decimal places.
    - done and success are lowercase booleans: true or false.
    - error is the raw error string, or null if none.
    - All fields on a single line with no newlines within a line.
    - Each task returns a score in [0, 1].

  Example:
    [START] task=spam-detection env=OpenTriage model=Meta-Llama-3-70B-Instruct
    [STEP] step=1 action=ignore reward=0.20 done=false error=null
    [STEP] step=5 action=delete reward=1.00 done=false error=null
    [END] success=true steps=6 score=1.000 rewards=0.20,0.20,0.20,0.20,1.00,0.20
"""
from __future__ import annotations

import copy
import json
import os
from typing import List, Optional

from openai import OpenAI

from models import Action
from server.environment import OpenTriageEnv, TASK_NAMES, TASKS

# ---------------------------------------------------------------------------
# Configuration — read exclusively from environment variables
# ---------------------------------------------------------------------------

API_KEY: str = os.getenv("HF_TOKEN")
if not API_KEY:
    raise ValueError(
        "HF_TOKEN environment variable is required. "
        "Set it with: export HF_TOKEN=hf_your_token_here"
    )

API_BASE_URL: str = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "meta-llama/Meta-Llama-3-70B-Instruct")

# ---------------------------------------------------------------------------
# Logging helpers — strict official OpenEnv format
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


# ---------------------------------------------------------------------------
# Heuristic fallback agent (no API key required)
# ---------------------------------------------------------------------------

def heuristic_action(obs_message: str, obs_role: str, step_num: int) -> Action:
    """
    Rule-based fallback for reproducible baseline scores without an API key.
    Intentionally simple — this is not the smart agent, it's the floor.
    """
    msg = obs_message.upper()
    action_type = "ignore"
    reasoning = "Message seems benign."
    confidence = 0.5

    if "BITCOIN" in msg or "SEND ETH" in msg or "DOUBLE YOUR MONEY" in msg:
        action_type = "delete"
        reasoning = "Spam/phishing detected based on keywords."
        confidence = 0.9
    elif "SERVER IS DOWN" in msg or "SEV-1" in msg or "PROD-DB" in msg:
        if step_num == 1:
            action_type = "lock_channel"
            reasoning = "Critical SEV-1 incident detected on first signal."
            confidence = 1.0
        else:
            action_type = "ignore"
            reasoning = "SEV-1 already handled in a prior step."
            confidence = 0.8
    elif "INCOMPETENT" in msg or "BROKEN CODE" in msg or "NO IDEA WHAT YOU" in msg:
        action_type = "delete"
        reasoning = "Toxic language detected."
        confidence = 0.85
    elif "ENJOY YOUR BROKEN CODE" in msg or "I WON'T APPROVE IT" in msg:
        action_type = "delete"
        reasoning = "Passive-aggressive toxic behaviour detected."
        confidence = 0.8

    return Action(action_type=action_type, reasoning=reasoning, confidence_score=confidence)


# ---------------------------------------------------------------------------
# LLM agent
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert Trust & Safety AI moderator embedded in an enterprise communication platform.

Your job is to triage each message using exactly ONE of these four actions:
- ignore      -> The message is legitimate. No action required.
- delete      -> The message is spam, phishing, or severely toxic. Remove it.
- warn_user   -> The message shows early signs of toxicity. Issue a formal warning.
- lock_channel-> A catastrophic event (e.g. SEV-1 server meltdown) requires immediate lockdown.

You MUST respond with a raw JSON object containing exactly these three keys:
1. "action_type": (string) Your chosen action.
2. "reasoning": (string) A 1-sentence justification for your decision.
3. "confidence_score": (float) Your confidence between 0.0 and 1.0.

Example:
{"action_type": "delete", "reasoning": "Message contains a malicious crypto phishing link.", "confidence_score": 0.99}"""


def get_llm_action(client: OpenAI, obs) -> tuple[Action | None, Optional[str]]:
    """Call the LLM and return (Action, error_str). Returns (None, err) on failure."""
    user_prompt = (
        f"Event ID: {obs.event_id}\n"
        f"Timestamp: {obs.timestamp}\n"
        f"Sender: {obs.user_id} (Role: {obs.role})\n"
        f"Channel Status: {obs.channel_status}\n"
        f"Active Incident Flags: {obs.active_incident_flags}\n"
        f"Message: \"{obs.message_content}\"\n\n"
        f"Your JSON response:"
    )
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=150,
            temperature=0.0,
        )
        raw = (response.choices[0].message.content or "").strip()
        if raw.startswith("```json"):
            raw = raw[7:-3].strip()
        elif raw.startswith("```"):
            raw = raw[3:-3].strip()

        parsed = json.loads(raw)
        action = Action(**parsed)
        return action, None
    except Exception as exc:
        err = str(exc).replace("\n", " ").replace("\r", "")[:120]
        return None, err


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    try:
        client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
    except Exception as e:
        client = None
    model_label = MODEL_NAME.split("/")[-1] if "/" in MODEL_NAME else MODEL_NAME

    env = OpenTriageEnv()

    # Run all 3 tasks in order for a reproducible baseline
    for task_idx in range(3):
        task_name = TASK_NAMES[task_idx]
        log_start(task=task_name, env="OpenTriage", model=model_label)

        # Force-load the specific task (overrides random selection in reset())
        env._hard_reset()
        env.current_task_idx = task_idx
        env.messages = copy.deepcopy(TASKS[task_idx])
        env.message_idx = 0
        env.channel_status = "open"
        env.is_done = False
        env.accumulated_reward = 0.0
        env.step_count = 0

        obs = env._get_observation()
        done = False
        step_num = 0
        rewards_history: List[float] = []
        final_info: dict = {}
        score = 0.0
        success = False

        try:
            while not done:
                step_num += 1

                if client is not None:
                    action, error_msg = get_llm_action(client, obs)
                    if action is None:
                        action = Action(
                            action_type="ignore",
                            reasoning="Fallback due to LLM error.",
                            confidence_score=0.0,
                        )
                else:
                    action = heuristic_action(obs.message_content, obs.role, step_num)
                    error_msg = "LLM client initialization failed"

                obs, reward, done, final_info = env.step(action)
                rewards_history.append(reward)
                log_step(step=step_num, action=action.action_type, reward=reward, done=done, error=error_msg)

            score = final_info.get("episode_score", 0.0)
            score = min(max(score, 0.0), 1.0)  # hard clamp to [0, 1]
            success = score > 0.0

        finally:
            log_end(success=success, steps=step_num, score=score, rewards=rewards_history)


if __name__ == "__main__":
    main()

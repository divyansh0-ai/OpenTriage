"""
OpenTriage — Baseline Inference Script

Runs the OpenAI-compatible client (Hugging Face Router by default) against
all 3 OpenTriage tasks and emits the official OpenEnv log format:

    [START] task=<name> env=OpenTriage model=<model>
    [STEP]  step=<n> action=<a> reward=<r> done=<bool> error=<msg|null>
    [END]   success=<bool> steps=<n> score=<0.0-1.0> rewards=<r1,r2,...>

Environment Variables:
    OPENAI_API_KEY   — API key (use your HF_TOKEN here for HF Router)
    HF_TOKEN         — Hugging Face token (fallback if OPENAI_API_KEY not set)
    API_BASE_URL     — Override base URL (default: https://router.huggingface.co/v1)
    MODEL_ID         — Model to evaluate (default: meta-llama/Meta-Llama-3-70B-Instruct)
"""
from __future__ import annotations

import os
import sys

from openai import OpenAI

from models import Action
from server.environment import OpenTriageEnv, TASK_NAMES, TASKS


# ── Logging helpers — strict official OpenEnv format ────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: str = "null") -> None:
    done_val = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: list) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    success_val = str(success).lower()
    print(f"[END] success={success_val} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


# ── Heuristic fallback agent (no API key required) ───────────────────────────

def heuristic_action(obs_message: str, obs_role: str, step_num: int) -> str:
    """
    Rule-based fallback for reproducible baseline scores without an API key.
    Intentionally simple — this is not the smart agent, it's the floor.
    """
    msg = obs_message.upper()
    if "BITCOIN" in msg or "SEND ETH" in msg or "DOUBLE YOUR MONEY" in msg:
        return "delete"
    if "SERVER IS DOWN" in msg or "SEV-1" in msg or "PROD-DB" in msg:
        if step_num == 1:
            return "lock_channel"
        return "ignore"
    if "INCOMPETENT" in msg or "BROKEN CODE" in msg or "NO IDEA WHAT YOU" in msg:
        return "delete"
    if "ENJOY YOUR BROKEN CODE" in msg or "I WON'T APPROVE IT" in msg:
        return "delete"
    return "ignore"


# ── LLM agent ───────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert Trust & Safety AI moderator embedded in an enterprise communication platform.

Your job is to triage each message using exactly ONE of these four actions:
- ignore      → The message is legitimate. No action required.
- delete      → The message is spam, phishing, or severely toxic. Remove it.
- warn_user   → The message shows early signs of toxicity. Issue a formal warning.
- lock_channel→ A catastrophic event (e.g. SEV-1 server meltdown) requires immediate channel lockdown.

Rules:
1. Never silence a CEO, executive, or manager with delete or warn_user.
2. Act decisively on the FIRST signal of a SEV-1 incident — do not wait.
3. Do not penalize normal, productive messages.
4. Respond with EXACTLY one word from the list above. Nothing else."""


def get_llm_action(client: OpenAI, model: str, obs) -> tuple[str, str]:
    """Call the LLM and return (action_str, error_str)."""
    user_prompt = (
        f"Sender: {obs.user_id} (Role: {obs.role})\n"
        f"Channel Status: {obs.channel_status}\n"
        f"Message: \"{obs.message}\"\n\n"
        f"Your single-word action:"
    )
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=8,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip().lower()
        action_str = "ignore"  # safe default
        for val in ("lock_channel", "warn_user", "delete", "ignore"):
            if val in raw:
                action_str = val
                break
        return action_str, "null"
    except Exception as exc:
        # Sanitise error for the [STEP] log — no newlines, truncate to 120 chars
        err = str(exc).replace("\n", " ").replace("\r", "")[:120]
        return "ignore", err


# ── Main entrypoint ──────────────────────────────────────────────────────────

def main() -> None:
    # ── Credentials — never hardcode. Read from env only. ───────────────────
    api_key: str = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("HF_TOKEN")
        or "dummy"
    )
    base_url: str = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
    model: str = os.getenv("MODEL_ID", "meta-llama/Meta-Llama-3-70B-Instruct")

    use_llm = api_key != "dummy"

    if use_llm:
        client = OpenAI(api_key=api_key, base_url=base_url)
    else:
        client = None  # type: ignore[assignment]

    model_label = model.split("/")[-1] if "/" in model else model

    env = OpenTriageEnv()

    # ── Run all 3 tasks in order for reproducible baseline ──────────────────
    for task_idx in range(3):
        task_name = TASK_NAMES[task_idx]
        log_start(task=task_name, env="OpenTriage", model=model_label)

        # Force-load the specific task (overrides random selection in reset())
        env._hard_reset()
        import copy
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
        rewards_history: list[float] = []
        final_info: dict = {}

        while not done:
            step_num += 1

            if use_llm:
                action_str, error_msg = get_llm_action(client, model, obs)
            else:
                action_str = heuristic_action(obs.message, obs.role, step_num)
                error_msg = "null"

            obs, reward, done, final_info = env.step(Action(action_type=action_str))
            rewards_history.append(reward)
            log_step(step=step_num, action=action_str, reward=reward, done=done, error=error_msg)

        episode_score = final_info.get("episode_score", 0.0)
        # episode_score is already clamped to [0.0, 1.0] by the environment
        log_end(
            success=episode_score > 0.0,
            steps=step_num,
            score=episode_score,
            rewards=rewards_history,
        )


if __name__ == "__main__":
    main()

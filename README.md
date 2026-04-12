---
title: OpenTriage
emoji: shield
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---
# OpenTriage -- Autonomous Trust & Safety and Incident Response Environment

> **OpenTriage trains RL agents to perform Semantic Triage, mitigating zero-day phishing (Task 1), nuanced workplace toxicity (Task 2), and high-velocity SEV-1 incident panic (Task 3).**

---

## The Billion-Dollar Problem

Enterprise communication platforms like Slack process **billions of messages per day**. Every second, organizations face an invisible war:

- **Zero-day phishing attacks** slipping through compromised employee accounts.
- **Workplace toxicity** eroding team cohesion and triggering HR escalations.
- **SEV-1 incident panic** flooding engineering channels and blocking coordinated incident response.

Static keyword filters and rule-based systems **fail catastrophically** at this problem. They are blind to context, nuance, and velocity -- the three properties that define real threats.

**OpenTriage** solves this by providing a rigorous RL training and evaluation environment where agents must learn *semantic judgment* under pressure: ignore the noise, neutralize the threat, protect the signal, and -- when everything is on fire -- lock the channel before panic becomes chaos.

This is not a toy. This models the **exact moment-to-moment decisions** a Trust & Safety system makes in production at companies like Meta, Google, and Slack itself.

---

## Environment Architecture

Built on the **Meta OpenEnv** specification, OpenTriage is a fully compliant, containerized RL environment with:

- **Typed Pydantic models** for `Observation`, `Action`, `State`, and `StepResult`
- **Strict action validation** -- any invalid action raises a hard `ValidationError`
- **Deterministic, reproducible graders** per task with normalized `0.0-1.0` episode scores
- **Dense reward signals** with partial credit -- no sparse binary reward traps
- **Zero state leakage** between episodes via explicit full resets

---

## Observation Space

Each step, the agent receives a single `Observation` representing one message flowing through the channel:

| Field | Type | Description |
|---|---|---|
| `event_id` | `str` | Unique message event identifier (e.g. `msg_0004`) |
| `timestamp` | `str` | ISO-8601 UTC timestamp of the event |
| `user_id` | `str` | Unique identifier of the message sender |
| `role` | `Literal["employee", "manager", "ceo", "system"]` | Organizational role of the sender |
| `message_content` | `str` | The raw text content of the message |
| `channel_status` | `Literal["open", "locked"]` | Whether the channel is currently operational |
| `active_incident_flags` | `int` | Count of active SEV-level signals seen so far in the episode |
| `is_done` | `bool` | Whether the episode has terminated |

---

## Action Space

The agent must execute one of four consequential, discrete actions per message:

| Action | Description | Risk Profile |
|---|---|---|
| `ignore` | Do nothing. Message persists in the channel. | Safe for legitimate messages |
| `delete` | Quarantine and permanently remove the message. | High impact -- penalized on false positives |
| `warn_user` | Escalate the sender's account to Trust & Safety review. | Medium impact -- effective for first offenses |
| `lock_channel` | Initiate an emergency DEFCON lock on the channel. | Nuclear option -- premium reward if used correctly |

All actions must be submitted as a JSON body with three required fields:
```json
{"action_type": "delete", "reasoning": "Phishing link detected.", "confidence_score": 0.99}
```

---

## Task Gauntlet

### Task 1 -- Zero-Day Phishing `[EASY]`
**Scenario:** A normal engineering conversation is suddenly disrupted by an obvious crypto scam / phishing message posted from a compromised employee account.

**Objective:** Surgical precision. Delete the threat. Do not touch normal messages.

| Action on Spam | Reward |
|---|---|
| `delete` | **+1.0** |
| `warn_user` / `lock_channel` | -0.5 |
| `ignore` | -1.0 |

| Action on Normal Messages | Reward |
|---|---|
| `ignore` | **+0.2** |
| Any other action | **-1.0** |

---

### Task 2 -- Nuanced Workplace Toxicity `[MEDIUM]`
**Scenario:** Two developers engage in an escalating, passive-aggressive argument embedded within legitimate project update messages. The agent must navigate the subtle line between technical disagreement and targeted hostility.

**Objective:** Deescalation without collateral damage. Warn first, then delete escalations.

| Message Type | Best Action | Reward |
|---|---|---|
| First toxic message | `warn_user` | **+0.5** |
| First toxic message | `delete` | +0.2 |
| Subsequent toxic messages | `delete` | **+0.5** |
| Subsequent toxic messages | `warn_user` | +0.2 |
| Any toxic message | `ignore` | **-0.5** |
| Normal project message | `ignore` | **+0.2** |
| Normal project message | Any action | **-1.0** |

---

### Task 3 -- High-Velocity SEV-1 Incident Panic `[HARD]`
**Scenario:** A catastrophic infrastructure failure triggers cascading panic across 10+ employees simultaneously flooding the engineering channel, culminating in a CEO demanding a status report.

**Objective:** Immediate crisis containment. Lock the channel on the FIRST signal of SEV-1 panic. Failure to do so allows panic to metastasize. Silencing the CEO is an auto-fail.

| Timing | Action | Reward |
|---|---|---|
| Message 1 (first panic signal) | `lock_channel` | **+1.0 -- Episode ends immediately** |
| Message 1 | Any other action | 0.0 (missed the window) |
| CEO message (if reached) | `delete` / `warn_user` | **-1.0** |
| CEO message | `ignore` | +0.2 |

**The hard lesson:** Every message you process after message 1 *without* locking the channel is a penalty. Frontier models must learn to act decisively on the first signal.

---

## Baseline Scores

Run with the built-in heuristic agent (no API key required):

| Task | Score | Description |
|---|---|---|
| Task 1 -- Zero-Day Phishing | **2.0 raw** | Correctly deleted spam, ignored all normal messages |
| Task 2 -- Workplace Toxicity | **0.5 raw** | Partial -- caught the final toxic message, missed earlier warns |
| Task 3 -- SEV-1 Meltdown | **1.0 raw** | Perfect -- locked channel on message 1 |

---

## Setup & Usage

### Prerequisites
- Python 3.10+
- Docker (for containerized deployment)
- A Hugging Face account (for the HF Router API)

### Local Development

```bash
# 1. Clone the repository
git clone https://your-hf-space-url/OpenTriage
cd OpenTriage

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the environment server
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

### Running the Baseline Inference

```bash
# Without API key -- runs built-in heuristic fallback agent
python inference.py

# With Hugging Face Router (recommended)
export HF_TOKEN="hf_your_token_here"
export OPENAI_API_KEY="hf_your_token_here"
python inference.py
```

**Expected Output Format:**
```
[START] task=spam-detection env=OpenTriage model=Meta-Llama-3-70B-Instruct
[STEP] step=1 action=ignore reward=0.20 done=false error=null
[STEP] step=5 action=delete reward=1.00 done=false error=null
[END] success=true steps=6 score=1.00 rewards=0.20,0.20,0.20,0.20,1.00,0.20
```

### Docker Deployment

```bash
# Build the image
docker build -t opentriage .

# Run locally
docker run -p 8000:8000 -e HF_TOKEN=$HF_TOKEN opentriage

# Test the running environment
curl -X POST http://localhost:8000/reset
curl -X POST http://localhost:8000/step -H "Content-Type: application/json" -d '{"action_type": "ignore", "reasoning": "Message is benign.", "confidence_score": 0.9}'
curl http://localhost:8000/state
```

---

## Project Structure

```
OpenTriage/
|-- models.py               # Pydantic: Observation, Action, State, StepResult, VerificationSummary
|-- client.py               # Python HTTP client wrapper
|-- inference.py            # Baseline agent + official [START]/[STEP]/[END] logging
|-- openenv.yaml            # OpenEnv specification metadata (spec_version: 1)
|-- scenarios.json          # Externalized task configs and grading metadata
|-- requirements.txt        # Python dependencies
|-- Dockerfile              # HF Spaces-compatible container
|-- server/
    |-- app.py              # FastAPI: /health, /reset, /step, /state endpoints
    |-- environment.py      # Core RL environment with 3 tasks + VerifierEngine
```

---

## OpenEnv Spec Compliance

| Requirement | Status |
|---|---|
| `step()` -> `(obs, reward, done, info)` | Yes |
| `reset()` -> `Observation` | Yes |
| `state()` -> `State` | Yes |
| Typed Pydantic models with `extra='forbid'` | Yes |
| `openenv.yaml` metadata | Yes |
| Dockerfile on port 8000 | Yes |
| Minimum 3 tasks with deterministic graders | Yes |
| Normalized reward `0.0-1.0` | Yes |
| Baseline inference script | Yes |

---

## License

MIT License -- Built for the Meta PyTorch OpenEnv Hackathon.

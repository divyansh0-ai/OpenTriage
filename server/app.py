"""
OpenTriage — FastAPI Environment Server
Exposes the OpenEnv-compliant REST interface for the RL environment.

Endpoints:
    GET  /health   Liveness check (required by OpenEnv spec)
    POST /reset    Reset the environment, returns initial Observation
    POST /step     Submit an Action, returns StepResult
    GET  /state    Full internal state dump for debugging
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from models import Action, Observation, State, StepResult
from server.environment import OpenTriageEnv

app = FastAPI(
    title="OpenTriage Environment Server",
    description="OpenEnv-compliant Trust & Safety triage environment.",
    version="1.0.0",
)

# CORS — required for Hugging Face Spaces cross-origin fetch calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# One global environment instance per container (standard OpenEnv pattern)
env = OpenTriageEnv()


@app.get("/health")
def health():
    """Liveness probe — required by the OpenEnv spec for container readiness checks."""
    return {"status": "ok"}


@app.post("/reset", response_model=Observation)
def reset():
    """Reset the environment and return the initial observation."""
    return env.reset()


@app.post("/step", response_model=StepResult)
def step(action: Action):
    """Submit an action and return (observation, reward, done, info)."""
    obs, reward, done, info = env.step(action)
    return StepResult(observation=obs, reward=reward, done=done, info=info)


@app.get("/state", response_model=State)
def state():
    """Return full internal environment state for debugging and evaluation harnesses."""
    return env.state()


def main():
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("server.app:app", host=host, port=port, reload=False)

if __name__ == "__main__":
    main()

from fastapi import FastAPI
from models import Observation, Action, StepResult, State
from server.environment import OpenTriageEnv

app = FastAPI(title="OpenTriage Env")

# Maintain a global environment since this is typically 1:1 in a container
env = OpenTriageEnv()

@app.post("/reset", response_model=Observation)
def reset():
    return env.reset()

@app.post("/step", response_model=StepResult)
def step(action: Action):
    obs, reward, done, info = env.step(action)
    return StepResult(observation=obs, reward=reward, done=done, info=info)

@app.get("/state", response_model=State)
def state():
    return env.state()

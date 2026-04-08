import requests
from models import Observation, Action, StepResult, State

class OpenTriageClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url

    def reset(self) -> Observation:
        response = requests.post(f"{self.base_url}/reset")
        response.raise_for_status()
        return Observation(**response.json())

    def step(self, action: Action) -> StepResult:
        response = requests.post(
            f"{self.base_url}/step", 
            json=action.model_dump()
        )
        response.raise_for_status()
        return StepResult(**response.json())

    def state(self) -> State:
        response = requests.get(f"{self.base_url}/state")
        response.raise_for_status()
        return State(**response.json())

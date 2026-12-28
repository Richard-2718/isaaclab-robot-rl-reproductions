"""Paper settings ported to the Isaac Lab 3.0 Direct task implementations."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Experiment:
    gym_id: str
    horizon: int
    epochs: int
    batches: int
    hidden: tuple[int, ...]
    kl: float
    budget: int
    local_iterations: int
    observation_width: int
    action_width: int
    wrench: tuple[int, ...] = ()

    def iterations(self, nenv: int) -> int:
        return ceil(self.budget / (nenv * self.horizon))

    def configure(self, agent):
        agent.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        agent.actor.hidden_dims = list(self.hidden)
        agent.critic.hidden_dims = list(self.hidden)
        agent.num_steps_per_env = self.horizon
        agent.algorithm.num_learning_epochs = self.epochs
        agent.algorithm.num_mini_batches = self.batches
        agent.algorithm.desired_kl = self.kl
        agent.save_interval = 50


def load(name: str) -> Experiment:
    path = Path(__file__).parent / "projects" / name / "experiment.toml"
    fields = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    fields["hidden"] = tuple(fields["hidden"])
    fields["wrench"] = tuple(fields.get("wrench", ()))
    return Experiment(**fields)


TASKS = {name: load(name) for name in ("ant", "humanoid", "franka")}

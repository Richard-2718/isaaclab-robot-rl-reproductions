"""CPU tests for terminal measurements with Isaac Lab style same-step resets."""

import json
import unittest
from types import SimpleNamespace

import torch

from evaluation import evaluate


class AutoResetEnv:
    """Two parallel episodes with different end times and overwritten observations."""

    num_envs = 2
    max_episode_length = 3
    device = "cpu"
    cfg = SimpleNamespace(success_drawer_pos_threshold=0.30)

    def __init__(self):
        self.unwrapped = self

    def seed(self, seed):
        self.used_seed = seed
        return seed

    def reset(self):
        self.tick = 0
        self.torso_position = torch.tensor([[4.0, 0, 0], [-5.0, 0, 0]])
        self._best_drawer_pos = torch.zeros(2)
        return torch.zeros(2), {}

    def _reset_idx(self, ids):
        self.torso_position[ids] = -100.0
        self._best_drawer_pos[ids] = 0.0

    def step(self, action):
        self.tick += 1
        self.torso_position[:, 0] += torch.tensor([-1.0, 2.0])
        self._best_drawer_pos[:] = torch.tensor([0.30, 0.32])
        self.reset_terminated = torch.tensor([True, False])
        self.reset_time_outs = torch.tensor([self.tick == 3, self.tick == 3])
        done = self.reset_terminated | self.reset_time_outs
        self._reset_idx(done.nonzero().flatten().int())
        return action, torch.tensor([1.0, 3.0]), done.long(), {}


class EvaluationTests(unittest.TestCase):
    def test_only_first_episode_and_pre_reset_position(self):
        env = AutoResetEnv()
        result = evaluate(env, lambda obs: obs, "ant", 17)
        self.assertEqual(env.used_seed, 17)
        self.assertNotIn("_reset_idx", vars(env))
        self.assertEqual(result["episodes"], 2)
        self.assertEqual(result["return_mean"], 5)
        self.assertEqual(result["return_std"], 4)
        self.assertEqual(result["steps_mean"], 2)
        self.assertEqual(result["success_rate"], 0.5)
        self.assertEqual(result["displacement_m_mean"], 2.5)
        first, last = result["episodes_data"]
        self.assertTrue(first["terminated"])
        self.assertFalse(first["truncated"])
        self.assertEqual(first["displacement_m"], -1)
        self.assertEqual(last["displacement_m"], 6)
        json.dumps(result, allow_nan=False)

    def test_fall_on_last_step_is_not_survival(self):
        class FallAtDeadline(AutoResetEnv):
            def step(self, action):
                result = super().step(action)
                if self.tick == self.max_episode_length:
                    self.reset_terminated[1] = True
                return result

        result = evaluate(FallAtDeadline(), lambda obs: obs, "humanoid", 4)
        self.assertEqual(result["success_rate"], 0)
        self.assertTrue(result["episodes_data"][1]["truncated"])

    def test_drawer_threshold_is_strict(self):
        result = evaluate(AutoResetEnv(), lambda obs: obs, "franka", 4)
        self.assertAlmostEqual(result["peak_opening_m_mean"], 0.31)
        self.assertEqual([row["success"] for row in result["episodes_data"]], [False, True])

    def test_reuse_buffers_created_in_training_inference_mode(self):
        class TrainingEnv(AutoResetEnv):
            def reset(self):
                self.buffer.zero_()
                return super().reset()

        env = TrainingEnv()
        with torch.inference_mode():
            env.buffer = torch.ones(2)
        evaluate(env, lambda obs: obs, "franka", 6)
        self.assertEqual(env.buffer.tolist(), [0, 0])

    def test_missing_terminal_state_rejected(self):
        env = AutoResetEnv()
        env.max_episode_length = 1
        with self.assertRaisesRegex(RuntimeError, "did not finish"):
            evaluate(env, lambda obs: obs, "ant", 4)

    def test_restore_existing_hook_on_failure(self):
        env = AutoResetEnv()
        previous = env._reset_idx
        env._reset_idx = previous

        def failing_policy(obs):
            raise ValueError("policy failure")

        with self.assertRaisesRegex(ValueError, "policy failure"):
            evaluate(env, failing_policy, "humanoid", 5)
        self.assertIs(env._reset_idx, previous)


if __name__ == "__main__":
    unittest.main()

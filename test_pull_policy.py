"""CPU checks of the action space, pre-saturation likelihood and PPO update."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import torch

import franka_ppo as fp
import pull_policy as pp


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.actor = pp.Actor()
        fp.initialize(self.actor)

    def test_partial_demonstration(self):
        from drawer_search import trajectory
        q = trajectory(torch.zeros(1, 10))[:, 0]
        centers = self.actor.center.repeat_interleave(torch.tensor(pp.BOUNDARIES).diff(), 0)
        actual = q[0] + centers[:, :7].cumsum(0) / 60
        torch.testing.assert_close(actual[:780], q[1:781], atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(actual[780:], actual[779].expand(180, -1))
        self.assertTrue((centers[:450, -1] > 0).all())
        self.assertTrue((centers[450:, -1] < 0).all())
        with self.assertRaises(ValueError):
            pp.imitate_prefix(q, centers[:, -1])

    def test_untrained_extrapolation(self):
        net = fp.extrapolate(self.actor)
        self.assertFalse(net.weight.any())
        self.assertFalse(self.actor.center[pp.START:, :7].any())
        z = torch.zeros(3, 8)
        for i in range(pp.START, pp.COUNT):
            torch.testing.assert_close(net.command(i, z), self.actor.center[pp.START-1].expand(3, -1))
        self.assertFalse(self.actor.command(pp.START, z)[:, :7].any())
        z[:, 5] = 1
        arm = self.actor.command(pp.START, z)[:, :7]
        ref = self.actor.center[pp.START-1, :7]
        torch.testing.assert_close(arm / arm[:, 5:6], (ref / ref[5]).expand(3, -1))

    def test_density_and_clipping(self):
        old = torch.randn(5, 7, 8)
        mean = old + 0.2
        z = old + torch.randn_like(old)
        normal = torch.distributions.Normal
        expected = (normal(mean, 1).log_prob(z) - normal(old, 1).log_prob(z)).sum(-1).exp()
        torch.testing.assert_close(pp.likelihood_ratio(mean, old, z), expected)
        self.assertAlmostEqual(pp.clipped_loss(torch.tensor([1.8, 0.1]), torch.tensor([1., -1.])).item(),
                               -0.2, places=6)

    def test_policy_gradient(self):
        x = torch.zeros(pp.COUNT, 512, pp.FEATURES)
        x[:, :, 0] = 1
        z = torch.randn(pp.COUNT, 512, 8)
        pos = torch.zeros(pp.COUNT + 1, 512)
        pos[-1] = z[-1, :, 5]
        batch = pp.Batch(x, self.actor(x).detach(), z, pos)
        log = pp.optimize(self.actor, torch.optim.Adam(self.actor.parameters(), lr=pp.LR), batch)
        self.assertGreater(log["kl"], 0)
        self.assertGreater(log["objective_gain"], 0)
        self.assertGreater(self.actor.weight[-1, 0, 5].item(), 0)
        self.assertTrue(torch.isfinite(pp.advantages(torch.zeros_like(pos))).all())

    def test_sample_count_and_late_cut(self):
        data = SimpleNamespace(soft_joint_pos_limits=SimpleNamespace(
            torch=torch.tensor([[[-3., 3.]] * 7])), default_joint_pos=SimpleNamespace(torch=torch.zeros(1, 7)))
        raw = SimpleNamespace(max_episode_length=960, step_dt=1/60, arm_joint_ids=list(range(7)),
                              _robot=SimpleNamespace(data=data),
                              cfg=SimpleNamespace(arm_action=SimpleNamespace(alpha=0.01)))
        with torch.no_grad():
            self.actor.weight[:, 0, 1] = 1
            full = pp.Controller(raw, self.actor)
            cut = pp.Controller(raw, self.actor, cut=True)
            sampler = pp.Controller(raw, self.actor, sample=True)
            state = {"policy": torch.zeros(1, 31)}
            for i in range(960):
                sampler(state)
                a, b = full(state), cut(state)
                if i < 780:
                    self.assertTrue(torch.equal(a, b))
                elif i == 780:
                    self.assertFalse(torch.equal(a, b))
            self.assertEqual(len(sampler.samples), pp.COUNT)
            with self.assertRaises(ValueError):
                full(state)

    def test_portable_weights(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "policy.pt"
            fp.save(self.actor, path, 43, 24)
            net, seed, step = fp.load(path, "cpu")
            self.assertEqual((seed, step), (43, 24))
            torch.testing.assert_close(net.state_dict(), self.actor.state_dict())

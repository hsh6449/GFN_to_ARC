"""Checks that the log-probabilities used in the loss match how actions are sampled."""
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("WANDB_MODE", "disabled")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch
from torch.distributions import Geometric

from gflow.gflownet_target import GFlowNet, argmin_geometric_log_probs
from replay_buffer import ReplayBuffer
import train

PROBS = [
    [0.1, 0.1, 0.1, 0.1, 0.1],
    [0.02, 0.02, 0.02, 0.02, 0.42],
    [0.6, 0.3, 0.05, 0.03, 0.01],
]


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(900, 10)

    def forward(self, state, mask=None):
        return torch.softmax(self.net(state.reshape(state.shape[0], -1)), -1), mask


def make_model(dist):
    torch.manual_seed(0)
    return GFlowNet(TinyPolicy(), device="cpu", num_actions=5, forward_dist=dist)


@pytest.mark.parametrize("p", PROBS)
def test_geometric_log_probs_match_sampler(p):
    torch.manual_seed(0)
    p, n = torch.tensor(p), 400_000
    actions = Geometric(probs=p.expand(n, -1)).sample().argmin(-1)
    empirical = torch.bincount(actions, minlength=5) / n
    exact = argmin_geometric_log_probs(p).exp()
    assert exact.sum().item() == pytest.approx(1, abs=1e-5)
    assert torch.allclose(empirical, exact, atol=4e-3)


@pytest.mark.parametrize("p", [[1e-20] * 5, [1.0, 0, 0, 0, 0], [0, 0, 0, 0, 1.0]])
def test_geometric_log_probs_are_finite(p):
    p = torch.tensor(p, requires_grad=True)
    log_probs = argmin_geometric_log_probs(p)
    log_probs.sum().backward()
    assert torch.isfinite(log_probs).all() and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("dist", ["geometric", "categorical"])
def test_given_action_is_scored_not_resampled(dist):
    model, state = make_model(dist), torch.rand(1, 30, 30)
    logpf = [model.forward_probs(state, None, sample=False, action=a)[0] for a in range(5)]
    again = [model.forward_probs(state, None, sample=False, action=a)[0] for a in range(5)]
    assert torch.equal(torch.cat(logpf), torch.cat(again))
    assert torch.cat(logpf).exp().sum().item() == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("dist", ["geometric", "categorical"])
def test_replay_update_trains_on_stored_actions(dist):
    model = make_model(dist)
    states, actions = [torch.rand(1, 30, 30) for _ in range(3)], [1, 3, 4]
    log = SimpleNamespace(traj=states, rewards=[torch.tensor(100.0)], actions=actions,
                          fwd_probs=[torch.zeros(1)] * 3, back_probs=[torch.zeros(1)] * 3,
                          policy_states=states)
    buffer = ReplayBuffer(10)
    train.add_to_replay(buffer, states[-1], log)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def log_pf():
        return sum(model.forward_probs(s, None, sample=False, action=a)[0].item()
                   for s, a in zip(states, actions))

    before = log_pf()
    for _ in range(20):
        train.update_off_policy(model, optimizer, None, buffer, 1, None)
    assert log_pf() > before + 0.5  # rewarded trajectory becomes more likely


def test_paper_variant_scores_sampled_step_count():
    model = make_model("geometric_paper")
    p = torch.tensor([[0.1, 0.3, 0.05, 0.2, 0.15]])
    for seed in range(200):
        torch.manual_seed(seed)
        steps = Geometric(probs=p[0]).sample()
        torch.manual_seed(seed)
        log_prob = model.logit_to_pf(p)
        a = steps.argmin()
        assert model.ac == a
        expected = steps[a] * torch.log1p(-p[0, a]) + torch.log(p[0, a])
        assert log_prob.item() == pytest.approx(expected.item(), abs=1e-5)


def test_paper_variant_rejects_replay():
    with pytest.raises(ValueError, match="off-policy"):
        make_model("geometric_paper").forward_probs(torch.rand(1, 30, 30), None, sample=False, action=1)


def test_exact_probability_is_the_default():
    assert train.CONFIG["FORWARD_DIST"] == "geometric"
    assert GFlowNet(TinyPolicy(), device="cpu").forward_dist == "geometric"

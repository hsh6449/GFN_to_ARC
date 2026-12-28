import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical, Geometric, OneHotCategorical

import numpy as np
from .log import Log
from collections import OrderedDict


def argmin_geometric_log_probs(p):
    """
    Log-probability of every action under a = argmin_i X_i, X_i ~ Geometric(p_i).

    X_i counts failures (support 0, 1, ...) and ties go to the lowest index, as in
    torch.argmin. Action a wins with X_a = k iff X_j > k for j < a and X_j >= k for
    j > a; summing over k gives

        P(a) = p_a * prod_{j<a} (1 - p_j) / (1 - prod_j (1 - p_j)).

    This is the probability the trajectory balance loss needs. It is not the
    Geometric(p_a) pmf evaluated at the action index a.
    """
    p = p.clamp(1e-20, 1 - 1e-6)
    log_q = torch.log1p(-p)
    log_q_before = torch.cumsum(log_q, dim=-1) - log_q
    log_norm = torch.log(-torch.expm1(log_q.sum(dim=-1, keepdim=True)))
    return torch.log(p) + log_q_before - log_norm


FORWARD_DISTS = ("geometric", "geometric_paper", "categorical")


class GFlowNet(nn.Module):
    def __init__(self, forward_policy, backward_policy=None, total_flow=None, env=None, device='cuda', env_style="point", num_actions=12, ep_len=10, forward_dist="geometric"):
        super().__init__()

        if total_flow is None:
            self.total_flow = nn.Parameter(torch.tensor(1.0).to(device))
        else:
            self.total_flow = total_flow  # Log Z 

        if backward_policy is not None:
            self.backward_policy = backward_policy.to(device)
        else:
            self.backward_policy = backward_policy

        self.forward_policy = forward_policy.to(device)
        self.env = env
        self.device = device
        self.actions = {}
        self.num_actions = num_actions
        self.max_length = ep_len
        if forward_dist not in FORWARD_DISTS:
            raise ValueError(f"Unknown forward_dist: {forward_dist} (choose from {FORWARD_DISTS})")
        self.forward_dist = forward_dist
        self.env_style = env_style  # "point", "bbox", etc.

        self.mask = None
        self.emb_dag = None
        self.dag_s = None
        self.ac = None

    def set_env(self, env):
        self.env = env

    def forward_probs(self, s, mask, sample=True, action=None):
        if sample:
            probs, selection = self.forward_policy(s, mask)
            return probs, selection
        else:
            probs, selection = self.forward_policy(s, mask)
            l = int(probs.shape[1] / 2)

            logpf = self.logit_to_pf(probs[:, :l], sample=False, action=action)
            logpb = self.logit_to_pb(probs[:, l:])
            return logpf, logpb

    def logit_to_pf(self, logits, sample=True, action=None):
        """
        Log-probability of an action under the forward policy. Samples a new action
        if `sample`, otherwise scores the given `action` (e.g. one from replay).

        "geometric" and "geometric_paper" sample alike, a = argmin_i X_i with
        X_i ~ Geometric(p_i), but score the action differently:
          geometric        exact P(argmin_i X_i = a)
          geometric_paper  Geometric(p_a) pmf at the sampled step count X_a
                           (Algorithm 1 of the paper; an approximation of the above)
        """
        p = logits[0]
        if self.forward_dist == "geometric_paper":
            if not sample:
                raise ValueError("geometric_paper scores the sampled step count X_a, which replay "
                                 "does not store; use forward_dist='geometric' for off-policy training")
            dist = Geometric(probs=p.clamp(1e-20, 1 - 1e-6))
            steps = dist.sample()
            self.ac = steps.argmin()
            return dist.log_prob(steps)[self.ac].reshape(1)

        if self.forward_dist == "geometric":
            log_probs = argmin_geometric_log_probs(p)
            if sample:
                self.ac = Geometric(probs=p.detach().clamp(1e-20, 1 - 1e-6)).sample().argmin()
        else:
            dist = Categorical(probs=p)
            log_probs = dist.logits
            if sample:
                self.ac = dist.sample()

        if not sample:
            self.ac = torch.as_tensor(action, device=p.device)
        return log_probs[self.ac].reshape(1)

    def logit_to_pb(self, logits):
        back_probs = logits
        back_probs_s = Categorical(logits=back_probs).log_prob(self.ac)
        if back_probs_s.dim() == 0:
            back_probs_s = back_probs_s.unsqueeze(0)
        return back_probs_s

    def sample_states(self, s0, info=None, return_log=True, batch_size=128, use_selection=False, actions_to_follow=None):
        """Roll out the policy, or follow `actions_to_follow` (e.g. a demonstration) if given."""
        if self.env is None:
            raise ValueError("Environment is not set. Please call set_env() before using this method.")

        iter = 0

        s = torch.tensor(s0["input"], dtype=torch.float).unsqueeze(0).to(self.device)
        answers = np.array(self.env.unwrapped.answer)
        t_ = torch.from_numpy(answers).unsqueeze(0).to(self.device)

        h, w = t_.shape[1], t_.shape[2]

        if use_selection:
            if self.mask is None or iter == 0:
                self.mask = torch.zeros((batch_size, 30, 30), dtype=torch.bool).to(self.device)
                self.mask[:, :h, :w] = True
        else:
            if batch_size > 1:
                self.mask = torch.zeros((batch_size, 30, 30), dtype=torch.bool).to(self.device)
                self.mask[:, :h, :w] = True
            else:
                self.mask = torch.zeros((30, 30), dtype=torch.bool).to(self.device)
                self.mask[:h, :w] = True

        log = Log(s[:, :3, :3], self.backward_policy, self.total_flow, self.env, tstate=s0, emb_s=None, num_actions=self.num_actions) if return_log else None
        is_done = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        while not is_done.all():
            iter += 1

            if use_selection:
                active_mask = (~is_done).unsqueeze(1).unsqueeze(2)
                probs_s, selection = self.forward_probs(s * active_mask, self.mask.clone() * active_mask, iter)
                prob = Categorical(probs=probs_s)
                ac = prob.sample()
                actions = tuple([selection[i] for i in range(batch_size)] + [ac.cpu().numpy()])
            else:
                probs, selection = self.forward_probs(s, self.mask, sample=True)
                l = int(probs.shape[1] / 2)

                if log is not None:
                    log.policy_states.append(s.clone())
                if actions_to_follow is None:
                    fwd_prob_s = self.logit_to_pf(probs[:, :l])
                else:
                    fwd_prob_s = self.logit_to_pf(probs[:, :l], sample=False, action=actions_to_follow[iter - 1])
                back_probs_s = self.logit_to_pb(probs[:, l:])

                actions = {
                    "operation": self.ac.cpu().numpy(),
                    "selection": self.mask.cpu().numpy()
                }

            results = self.env.step(actions)
            states, rewards, dones, truncated, infos = results

            gamma = 0.9
            is_done = torch.tensor(dones, device=self.device)
            rewards = torch.tensor(rewards, dtype=torch.float, device=self.device) * 15 * (gamma ** iter)

            s = torch.where(~is_done, torch.tensor(states['grid'], dtype=torch.float, device=self.device).unsqueeze(0), s)

            if use_selection:
                for i, sel in enumerate(selection):
                    if not is_done[i]:
                        self.mask[i, sel[0], sel[1]] = True

            if return_log:
                log.log(s=s.clone(), probs=fwd_prob_s, back_probs=back_probs_s, actions=self.ac, tstate=states, rewards=rewards, done=is_done)

            if (iter >= self.max_length) or is_done.all() or (
                    actions_to_follow is not None and iter >= len(actions_to_follow)):
                break

        return s, log if return_log else s

"""PER adapter and importance-weighted Huber update for the ReLU experiment.

Reuses the project's proportional sum/min-tree implementation. The Q target
stays vanilla DQN. Priority updates use the absolute pre-optimizer TD error.
"""
import numpy as np
import torch
from torch import nn

from dqn_per.prioritized_replay import PrioritizedReplayMemory
from train_dqn_stable import td_targets


class PrioritizedReplay(PrioritizedReplayMemory):
    def push(self, state, action, reward, next_state, done):
        super().push((state.copy(), action, reward, next_state.copy(), done))


def annealed_beta(decisions, steps, start=.4, end=1.):
    if steps <= 0 or not 0 <= start <= end <= 1:
        raise ValueError('Invalid beta schedule')
    return start+(end-start)*min(1., max(0., decisions/steps))


def optimize_per(policy, target, optimizer, memory, batch_size, beta, gamma, clip_norm):
    batch, indices, weights = memory.sample(batch_size, beta=beta)
    states = torch.from_numpy(np.stack([b[0] for b in batch]))
    actions = torch.tensor([b[1] for b in batch], dtype=torch.long)
    rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    next_states = torch.from_numpy(np.stack([b[3] for b in batch]))
    dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)
    all_q = policy(states)
    current = all_q.gather(1, actions[:, None]).squeeze(1)
    expected = td_targets(target, next_states, rewards, dones, gamma)
    td_errors = expected-current
    per_sample_loss = nn.functional.smooth_l1_loss(current, expected, beta=1., reduction='none')
    is_weights = torch.as_tensor(weights, dtype=torch.float32)
    loss = (is_weights*per_sample_loss).mean()
    if not torch.isfinite(loss) or not torch.isfinite(td_errors).all():
        raise FloatingPointError('Non-finite PER optimization')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    before = nn.utils.clip_grad_norm_(policy.parameters(), clip_norm, error_if_nonfinite=True)
    # Snapshot errors before modifying parameters, even if the optimizer changes them in place.
    errors_np = td_errors.detach().cpu().numpy().copy()
    optimizer.step()
    memory.update_priorities(indices, errors_np)
    return dict(loss=float(loss.item()), abs_td_error=float(td_errors.detach().abs().mean().item()),
                q_abs_max=float(all_q.detach().abs().max().item()), grad_norm_before=float(before),
                grad_norm_after=min(float(before), clip_norm),
                mean_is_weight=float(is_weights.mean().item()), min_is_weight=float(is_weights.min().item()),
                per_beta=float(beta), priority_max_seen=float(memory.max_priority))

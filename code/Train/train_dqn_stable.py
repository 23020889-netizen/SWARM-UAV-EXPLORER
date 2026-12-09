"""Train unrestricted vanilla DQN with optimization support and an activation ablation.

No Safety mask, BFS, heuristic, Double DQN, or prioritized replay is used.
Layer dimensions, rewards, gamma, epsilon schedule and done semantics stay intact.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from environment_random import RandomGridEnvironment

ROOT = Path(__file__).resolve().parent


class DQN(nn.Module):
    def __init__(self, input_dim=204, output_dim=25, activation='relu'):
        super().__init__()
        activations = {'relu': nn.ReLU, 'gelu': nn.GELU}
        if activation not in activations:
            raise ValueError(f'Unsupported activation: {activation}')
        self.activation = activation
        activation_class = activations[activation]
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), activation_class(),
            nn.Linear(256, 128), activation_class(), nn.Linear(128, output_dim))

    def forward(self, x):
        return self.net(x)


class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state.copy(), action, reward, next_state.copy(), done))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


def load_dqn_checkpoint(path):
    """Load activation metadata; checkpoints without metadata use original ReLU."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    activation = checkpoint.get('config', {}).get('activation', 'relu')
    net = DQN(activation=activation)
    net.load_state_dict(checkpoint['policy_net'], strict=True)
    net.eval()
    return net, checkpoint


def select_action(net, state, epsilon, rng=random):
    if epsilon > 0 and rng.random() < epsilon:
        return rng.randrange(25)
    with torch.no_grad():
        return int(net(torch.as_tensor(state, dtype=torch.float32)).argmax().item())


def td_targets(target_net, next_states, rewards, dones, gamma):
    # Vanilla DQN: only target_net selects AND evaluates the maximum over ALL 25 actions.
    with torch.no_grad():
        return rewards + gamma * (1 - dones) * target_net(next_states).max(dim=1).values


def optimize(policy, target, optimizer, batch, gamma, clip_norm):
    states = torch.from_numpy(np.stack([b[0] for b in batch]))
    actions = torch.tensor([b[1] for b in batch], dtype=torch.long)
    rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    next_states = torch.from_numpy(np.stack([b[3] for b in batch]))
    dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)
    all_q = policy(states)
    current = all_q.gather(1, actions[:, None]).squeeze(1)
    expected = td_targets(target, next_states, rewards, dones, gamma)
    loss = nn.functional.smooth_l1_loss(current, expected, beta=1.0)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite TD loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    before = nn.utils.clip_grad_norm_(policy.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.item()), abs_td_error=float((expected-current).abs().mean().item()),
                q_abs_max=float(all_q.detach().abs().max().item()),
                grad_norm_before=float(before), grad_norm_after=min(float(before), clip_norm))


def make_env(seed, max_steps):
    return RandomGridEnvironment(size=10, obstacle_count=5, max_steps=max_steps, seed=seed)


def rollout(net, env):
    state = env.get_state()
    reward_sum = 0.0
    revisits = 0
    for _ in range(env.max_steps):
        action = select_action(net, state, 0.0)
        state, reward, done, info = env.step(action // 5, action % 5)
        reward_sum += reward
        revisits += 2 - info['new_cells']
        if done:
            break
    coverage = float(env.coverage())
    return dict(coverage=coverage, collisions=env.collisions, steps=env.steps,
                revisit_count=revisits, step_reward_sum=reward_sum,
                total_reward=reward_sum+300*coverage-10*env.collisions-.2*env.steps,
                reached_98_percent=coverage >= .98)


def aggregate(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in
            ['coverage', 'collisions', 'steps', 'revisit_count', 'step_reward_sum',
             'total_reward', 'reached_98_percent']}


def validation(net, seeds, max_steps):
    return aggregate([rollout(net, make_env(seed, max_steps)) for seed in seeds])


def read_fixed_maps(path, max_steps):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    envs = []
    for row in rows:
        env = make_env(0, max_steps)
        env.grid[:] = 0
        env.visited[:] = 0
        env.uav1 = [int(row['uav1_x']), int(row['uav1_y'])]
        env.uav2 = [int(row['uav2_x']), int(row['uav2_y'])]
        for i in range(1, 6):
            env.grid[int(row[f'obs{i}_y']), int(row[f'obs{i}_x'])] = -1
        for pos in [env.uav1, env.uav2]:
            if not env.valid(pos):
                raise ValueError('Invalid fixed-map start position')
            env.visited[pos[1], pos[0]] = 1
        env.steps = env.collisions = 0
        env.path1, env.path2 = [tuple(env.uav1)], [tuple(env.uav2)]
        envs.append((row['map_id'], env))
    return envs


def evaluate_fixed(net, maps, max_steps, filename):
    rows = [dict(map_id=map_id, **rollout(net, env))
            for map_id, env in read_fixed_maps(maps, max_steps)]
    with filename.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return aggregate(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=800)
    parser.add_argument('--max-steps', type=int, default=250)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--activation', choices=['relu', 'gelu'], default='relu')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=.95)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--capacity', type=int, default=20000)
    parser.add_argument('--warmup', type=int, default=2000)
    parser.add_argument('--clip-norm', type=float, default=10.0)
    parser.add_argument('--target-updates', type=int, default=1000)
    parser.add_argument('--validation-every', type=int, default=20)
    parser.add_argument('--validation-maps', type=int, default=20)
    parser.add_argument('--validation-seed', type=int, default=1000000)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'runs'/'dqn_stable_800_seed42')
    args = parser.parse_args()
    for key in ['episodes', 'max_steps', 'batch_size', 'capacity', 'warmup',
                'target_updates', 'validation_every', 'validation_maps', 'threads']:
        if getattr(args, key) <= 0:
            parser.error(f'{key} must be positive')
    if args.warmup > args.capacity or args.batch_size > args.capacity:
        parser.error('warmup and batch-size must not exceed capacity')
    if args.lr <= 0 or args.clip_norm <= 0 or not 0 <= args.gamma <= 1:
        parser.error('Invalid lr, clip-norm or gamma')
    if args.validation_seed < args.episodes:
        parser.error('Validation seeds must be disjoint from training seeds')
    return args


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    policy, target = DQN(activation=args.activation), DQN(activation=args.activation)
    target.load_state_dict(policy.state_dict())
    target.eval()
    target.requires_grad_(False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    memory = ReplayMemory(args.capacity)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(network=[204, 256, 128, 25], algorithm='vanilla_DQN',
                  loss='Huber_beta_1', replay='uniform', device='cpu',
                  epsilon_start=1.0, epsilon_decay=.995, epsilon_min=.05,
                  safety=False, bfs=False, heuristic=False, double_dqn=False,
                  torch_version=str(torch.__version__),
                  environment_sha256=hashlib.sha256((ROOT/'environment_random.py').read_bytes()).hexdigest(),
                  trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  done_semantics='original: coverage>=.98 OR steps>=max_steps',
                  reporting_reward='step_reward_sum + 300*coverage - 10*collisions - .2*steps')
    (args.output_dir/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    seeds = range(args.validation_seed, args.validation_seed+args.validation_maps)
    updates = decisions = 0
    epsilon = 1.0
    best_key = None
    best_episode = None
    best_metrics = None
    started = time.perf_counter()
    history = []

    def save(name, episode):
        torch.save(dict(policy_net=policy.state_dict(), target_net=target.state_dict(),
                        optimizer=optimizer.state_dict(), epsilon=epsilon, episode=episode,
                        updates=updates, decisions=decisions, config=config,
                        best_validation_episode=best_episode, best_validation_metrics=best_metrics,
                        checkpoint_use='inference; exact training resume requires replay and RNG states'),
                   args.output_dir/name)

    fields = ['episode', 'total_reward', 'step_reward_sum', 'coverage', 'collisions',
              'steps', 'revisit_count', 'epsilon', 'epsilon_used', 'done',
              'reached_98_percent', 'mean_loss', 'mean_abs_td_error', 'q_abs_max',
              'grad_norm_before_max', 'grad_norm_after_max', 'updates', 'buffer_size',
              'episode_time_s']
    val_fields = ['episode', 'updates', 'coverage', 'collisions', 'steps', 'revisit_count',
                  'step_reward_sum', 'total_reward', 'reached_98_percent']
    with (args.output_dir/'train_log.csv').open('w', newline='', encoding='utf-8') as log, \
            (args.output_dir/'validation_log.csv').open('w', newline='', encoding='utf-8') as val_log:
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        val_writer = csv.DictWriter(val_log, fieldnames=val_fields)
        val_writer.writeheader()
        initial = validation(policy, seeds, args.max_steps)
        val_writer.writerow(dict(episode=-1, updates=0, **initial))
        val_log.flush()
        for episode in range(args.episodes):
            episode_started = time.perf_counter()
            env = make_env(episode, args.max_steps)
            state = env.get_state()
            step_reward_sum = 0.0
            revisits = 0
            metrics = []
            epsilon_used = epsilon
            for _ in range(args.max_steps):
                action = select_action(policy, state, epsilon)
                next_state, reward, done, info = env.step(action//5, action%5)
                memory.push(state, action, reward, next_state, done)
                state = next_state
                step_reward_sum += reward
                revisits += 2-info['new_cells']
                decisions += 1
                if len(memory) >= max(args.warmup, args.batch_size):
                    metrics.append(optimize(policy, target, optimizer,
                                            memory.sample(args.batch_size), args.gamma, args.clip_norm))
                    updates += 1
                    if updates % args.target_updates == 0:
                        target.load_state_dict(policy.state_dict())
                if done:
                    break
            coverage = float(env.coverage())
            epsilon = max(.05, epsilon*.995)
            row = dict(episode=episode, total_reward=step_reward_sum+300*coverage-10*env.collisions-.2*env.steps,
                       step_reward_sum=step_reward_sum, coverage=coverage, collisions=env.collisions,
                       steps=env.steps, revisit_count=revisits, epsilon=epsilon, epsilon_used=epsilon_used,
                       done=done, reached_98_percent=coverage >= .98, updates=updates,
                       buffer_size=len(memory), episode_time_s=time.perf_counter()-episode_started,
                       mean_loss=float(np.mean([m['loss'] for m in metrics])) if metrics else '',
                       mean_abs_td_error=float(np.mean([m['abs_td_error'] for m in metrics])) if metrics else '',
                       q_abs_max=max((m['q_abs_max'] for m in metrics), default=''),
                       grad_norm_before_max=max((m['grad_norm_before'] for m in metrics), default=''),
                       grad_norm_after_max=max((m['grad_norm_after'] for m in metrics), default=''))
            history.append(row)
            writer.writerow(row)
            log.flush()
            if (episode+1) % args.validation_every == 0 or episode == args.episodes-1:
                val = validation(policy, seeds, args.max_steps)
                val_writer.writerow(dict(episode=episode, updates=updates, **val))
                val_log.flush()
                key = (val['coverage'], -val['collisions'], val['total_reward'])
                if best_key is None or key > best_key:
                    best_key, best_episode, best_metrics = key, episode, val
                    save('best_validation_model.pth', episode)
                save('latest_model.pth', episode)
                print(f"Episode {episode+1}/{args.episodes} | train coverage {coverage:.3f} | "
                      f"validation coverage {val['coverage']:.3f} | collisions {val['collisions']:.1f} | "
                      f"epsilon {epsilon:.3f} | updates {updates}", flush=True)
        save('final_model.pth', args.episodes-1)
    summary = dict(episodes_completed=len(history), updates=updates, decisions=decisions,
                   training_and_validation_time_s=time.perf_counter()-started,
                   first100_training=aggregate(history[:100]), last100_training=aggregate(history[-100:]),
                   best_validation_episode=best_episode, best_validation=best_metrics)
    maps = ROOT/'results'/'maps_100_random.csv'
    if maps.exists():
        test = {}
        for name, model_file in [('final', args.output_dir/'final_model.pth'),
                                 ('best_validation', args.output_dir/'best_validation_model.pth'),
                                 ('original', ROOT/'models'/'original_drl_model.pth')]:
            if model_file.exists():
                # Old checkpoints are ReLU. A GELU checkpoint has matching weight shapes,
                # but must be evaluated with GELU rather than a hard-coded ReLU evaluator.
                net, _ = load_dqn_checkpoint(model_file)
                test[name] = evaluate_fixed(net, maps, args.max_steps,
                                            args.output_dir/f'{name}_100_maps_results.csv')
        summary['fixed_100_maps_greedy'] = test
        summary['fixed_maps_sha256'] = hashlib.sha256(maps.read_bytes()).hexdigest()
    (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

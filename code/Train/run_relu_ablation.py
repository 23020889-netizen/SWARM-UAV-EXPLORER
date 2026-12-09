"""ReLU 800-episode four-model training and document CSV deliverables.

Production episodes are fixed at 800. --smoke-test is a separate, clearly marked
2-episode integration check, never a replacement for a production run.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ablation_controllers import Controller, Decision, LABELS
from train_dqn_stable import (DQN, ReplayMemory, ROOT, load_dqn_checkpoint,
                              make_env, optimize, read_fixed_maps)

EPISODES = 800
MODELS = ['safety', 'safety_bfs', 'hybrid']
ALL_MODELS = ['dqn']+MODELS
PREFIX = {'dqn': 'original_drl', 'safety': 'dqn_safety',
          'safety_bfs': 'dqn_safety_bfs', 'hybrid': 'hybrid'}
COUNTS = ['safety_override', 'bfs_guidance', 'bfs_fallback', 'hybrid_guidance',
          'him_activated', 'unsafe_proposal', 'candidate_actions_evaluated',
          'safe_candidates_scored', 'bfs_searches']
REQUIREMENTS_DOC = Path('C:/Users/ADMIN/Downloads/Kq DQN-1 (1).docx')


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No actual observations for {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean(rows, key):
    return float(np.mean([float(row[key]) for row in rows]))


def held_epsilon(episode_index, cfg):
    """100 held episodes means indices 0..99 use 1, index 100 starts at .995.

    With a zero hold, this is the usual DQN epsilon schedule from index zero.
    """
    hold = cfg.get('epsilon_hold_episodes', 0) or cfg.get('safety_epsilon_hold_episodes', 0)
    exponent = episode_index if hold == 0 else max(0, episode_index-hold+1)
    return max(cfg['epsilon_min'], cfg['epsilon_start']*cfg['epsilon_decay']**exponent)


def evaluation_models(cfg):
    """Keep one DQN, using its fresh checkpoint when it is trained in this run."""
    return list(dict.fromkeys(['dqn']+cfg['models']))


def episode_metrics(env, r_sum, revisits, decisions):
    n = len(decisions)
    coverage = float(env.coverage())
    counts = {key: sum(getattr(d, key) for d in decisions) for key in COUNTS}
    recovery_calls = sum(d.bfs_guidance+d.bfs_fallback+d.hybrid_guidance+d.him_activated for d in decisions)
    recovery_ms = sum(d.recovery_time_ms for d in decisions)
    decision_ms = sum(d.decision_time_ms for d in decisions)
    return dict(coverage=coverage, coverage_percent=100*coverage, steps=env.steps,
                collisions=env.collisions, revisit_count=revisits, r_sum=r_sum,
                r_episode=r_sum+300*coverage-10*env.collisions-.2*env.steps,
                reached_98_percent=int(coverage >= .98), decisions=n, **counts,
                recovery_calls=recovery_calls, total_recovery_time_ms=recovery_ms,
                mean_recovery_time_ms=recovery_ms/recovery_calls if recovery_calls else None,
                total_inference_time_ms=decision_ms,
                average_decision_time_ms=decision_ms/n if n else None,
                him_activation_rate_percent=100*counts['him_activated']/n if n else 0.,
                recovery_activation_rate_percent=100*recovery_calls/n if n else 0.,
                safety_override_rate_percent=100*counts['safety_override']/n if n else 0.,
                bfs_fallback_rate_percent=100*counts['bfs_fallback']/n if n else 0.)


def run_episode(net, env, model, capture=False):
    controller = Controller(model, net)
    state = env.get_state()
    decisions = []
    r_sum = 0.
    revisits = 0
    trajectory = []

    def snapshot(step, reward, decision=None):
        coverage = float(env.coverage())
        data = dict(step=step, uav1_x=env.uav1[0], uav1_y=env.uav1[1],
                    uav2_x=env.uav2[0], uav2_y=env.uav2[1], coverage=coverage,
                    coverage_percent=100*coverage, visited_cells=int(env.visited.sum()),
                    collisions=env.collisions, revisit_count=revisits, reward=reward,
                    r_sum=r_sum, r_episode_so_far=r_sum+300*coverage-10*env.collisions-.2*step)
        data.update(asdict(decision) if decision else asdict(Decision(action_source='initial')))
        if decision is None:
            data['joint_action'] = -1
        return data

    if capture:
        trajectory.append(snapshot(0, 0.))
    for _ in range(env.max_steps):
        decision = controller.choose(env, state, training=False)
        state, reward, done, info = env.step(decision.joint_action//5, decision.joint_action%5)
        decisions.append(decision)
        r_sum += reward
        revisits += 2-info['new_cells']
        if capture:
            trajectory.append(snapshot(env.steps, reward, decision))
        if done:
            break
    return episode_metrics(env, r_sum, revisits, decisions), trajectory


def validate(net, model, cfg):
    rows = [run_episode(net, make_env(seed, cfg['max_steps']), model)[0]
            for seed in range(cfg['validation_seed'], cfg['validation_seed']+cfg['validation_maps'])]
    return {key: mean(rows, key) for key in ['coverage', 'coverage_percent', 'steps', 'collisions',
                                             'revisit_count', 'r_sum', 'r_episode', 'reached_98_percent']}


def net_weights_hash(net):
    digest = hashlib.sha256()
    for key, value in net.state_dict().items():
        digest.update(key.encode())
        digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def train_model(model, cfg, out):
    out.mkdir(parents=True, exist_ok=False)
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    policy = DQN(activation='relu')
    target = DQN(activation='relu')
    initial_hash = net_weights_hash(policy)
    target.load_state_dict(policy.state_dict())
    target.eval().requires_grad_(False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg['lr'])
    use_per = cfg['replay'] == 'proportional_PER'
    if use_per:
        from per_replay import PrioritizedReplay
        replay = PrioritizedReplay(cfg['capacity'], alpha=cfg['per_alpha'],
                                   priority_epsilon=cfg['per_priority_epsilon'], seed=cfg['seed'])
    else:
        replay = ReplayMemory(cfg['capacity'])
    epsilon = cfg['epsilon_start']
    updates = total_steps = 0
    best_key = None
    best_episode = None
    best_metrics = None
    config = dict(cfg, model=model, model_label=LABELS[model], initial_weights_sha256=initial_hash,
                  loss_weighting='PER_importance_sampling' if use_per else 'uniform',
                  safety=model != 'dqn', bfs=model in ['safety_bfs', 'hybrid'], heuristic=model == 'hybrid',
                  td_target='r + gamma*(1-done)*max_all_25(target_net(next_state))',
                  checkpoint_selection='coverage descending, collisions ascending, r_episode descending',
                  train_map_seed_rule='episode index 0..799',
                  candidate_scoring='B only' if model == 'safety_bfs' else 'G+B+R' if model == 'hybrid' else 'none',
                  training_behavior=('unrestricted random exploration; guided G+B+R; unsafe OR stuck>=5 HIM'
                                     if model == 'hybrid' else 'safe random; guided B; unsafe-only BFS'
                                     if model == 'safety_bfs' else 'epsilon-greedy with safety correction'
                                     if model == 'safety' else 'unrestricted epsilon-greedy over all 25 actions'),
                  test_behavior='no epsilon or scheduled guidance; model-specific correction only')
    (out/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

    def save(filename, episode):
        torch.save(dict(policy_net=policy.state_dict(), target_net=target.state_dict(),
                        optimizer=optimizer.state_dict(), config=config, epsilon=epsilon,
                        episode=episode, updates=updates, decisions=total_steps,
                        best_validation_episode=best_episode, best_validation_metrics=best_metrics,
                        checkpoint_use='inference; replay/RNG not included for exact resume'), out/filename)

    started = time.perf_counter()
    initial = validate(policy, model, cfg)
    validation_rows = [dict(episode=-1, episode_number=0, updates=0, **initial)]
    history = []
    log = None
    try:
        for episode in range(cfg['episodes']):
            tick = time.perf_counter()
            env = make_env(episode, cfg['max_steps'])
            controller = Controller(model, policy)
            state = env.get_state()
            r_sum = 0.
            revisits = 0
            optimization = []
            decisions = []
            epsilon_used = epsilon
            guide = max(.10, .80-(.80-.10)*episode/300) if model in ['safety_bfs', 'hybrid'] else 0.
            for _ in range(cfg['max_steps']):
                decision = controller.choose(env, state, epsilon, guide, training=True)
                next_state, reward, done, info = env.step(decision.joint_action//5, decision.joint_action%5)
                replay.push(state, decision.joint_action, reward, next_state, done)
                state = next_state
                r_sum += reward
                revisits += 2-info['new_cells']
                decisions.append(decision)
                total_steps += 1
                if len(replay) >= max(cfg['warmup'], cfg['batch_size']):
                    if use_per:
                        from per_replay import annealed_beta, optimize_per
                        beta = annealed_beta(total_steps, cfg['per_beta_steps'], cfg['per_beta_start'], 1.)
                        optimization.append(optimize_per(policy, target, optimizer, replay,
                                                         cfg['batch_size'], beta, cfg['gamma'], cfg['clip_norm']))
                    else:
                        optimization.append(optimize(policy, target, optimizer,
                                                     replay.sample(cfg['batch_size']), cfg['gamma'], cfg['clip_norm']))
                    updates += 1
                    if updates % cfg['target_updates'] == 0:
                        target.load_state_dict(policy.state_dict())
                if done:
                    break
            if cfg.get('epsilon_hold_episodes', 0) or cfg.get('safety_epsilon_hold_episodes', 0):
                epsilon = held_epsilon(episode+1, cfg)
            else:
                # Preserve the legacy schedule and numerical update for default runs.
                epsilon = max(cfg['epsilon_min'], epsilon*cfg['epsilon_decay'])
            row = dict(model=model, episode=episode, episode_number=episode+1,
                       **episode_metrics(env, r_sum, revisits, decisions), done=int(done),
                       epsilon=epsilon, epsilon_used=epsilon_used, guide_prob=guide,
                       exploration_count=sum(d.exploration_used for d in decisions),
                       exploration_rate_percent=100*sum(d.exploration_used for d in decisions)/len(decisions),
                       greedy_count=sum(1-d.exploration_used for d in decisions),
                       updates=updates, episode_updates=len(optimization), buffer_size=len(replay),
                       mean_loss=float(np.mean([m['loss'] for m in optimization])) if optimization else None,
                       mean_abs_td_error=float(np.mean([m['abs_td_error'] for m in optimization])) if optimization else None,
                       mean_is_weight=float(np.mean([m.get('mean_is_weight', 1.) for m in optimization])) if optimization else None,
                       min_is_weight=min((m.get('min_is_weight', 1.) for m in optimization), default=None),
                       per_beta=(cfg['per_beta_start']+(1.-cfg['per_beta_start'])*min(1., total_steps/cfg['per_beta_steps'])) if use_per else None,
                       priority_max_seen=float(replay.max_priority) if use_per else None,
                       q_abs_max=max((m['q_abs_max'] for m in optimization), default=None),
                       grad_norm_before_max=max((m['grad_norm_before'] for m in optimization), default=None),
                       grad_norm_after_max=max((m['grad_norm_after'] for m in optimization), default=None),
                       episode_time_s=time.perf_counter()-tick)
            if log is None:
                log = (out/'train_log.csv').open('w', encoding='utf-8-sig', newline='')
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            history.append(row)
            if (episode+1) % cfg['validation_every'] == 0 or episode+1 == cfg['episodes']:
                val = validate(policy, model, cfg)
                validation_rows.append(dict(episode=episode, episode_number=episode+1, updates=updates, **val))
                write_csv(out/'validation_log.csv', validation_rows)
                key = (val['coverage'], -val['collisions'], val['r_episode'])
                if best_key is None or key > best_key:
                    best_key, best_episode, best_metrics = key, episode, val
                    save('best_validation_model.pth', episode)
                save('latest_model.pth', episode)
                print(f"{LABELS[model]} {episode+1}/{cfg['episodes']} | "
                      f"train coverage={100*row['coverage']:.2f}% | val={100*val['coverage']:.2f}% | "
                      f"val collisions={val['collisions']:.2f} | updates={updates}", flush=True)
        save('final_model.pth', cfg['episodes']-1)
    finally:
        if log is not None:
            log.close()
    summary = dict(model=model, episodes_completed=len(history), decisions=total_steps, updates=updates,
                   training_and_validation_time_s=time.perf_counter()-started,
                   best_validation_episode=best_episode, best_validation=best_metrics)
    (out/'training_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    write_csv(out/'training_summary.csv', [dict(model=model, window=label,
              **{key: mean(part, key) for key in ['coverage_percent', 'collisions', 'steps', 'revisit_count', 'r_sum', 'r_episode']})
              for label, part in [('first100', history[:100]), ('last100', history[-100:])]])
    return summary


def summarize_test(model, rows, checkpoint):
    calls = sum(r['recovery_calls'] for r in rows)
    him = sum(r['him_activated'] for r in rows)
    steps = sum(r['steps'] for r in rows)
    recovery_ms = sum(r['total_recovery_time_ms'] for r in rows)
    summary = dict(model=model, method=LABELS[model], checkpoint=checkpoint,
                   n_maps=len(rows), **{key: mean(rows, key) for key in
                   ['coverage_percent', 'steps', 'collisions', 'revisit_count', 'r_sum', 'r_episode',
                    'average_decision_time_ms', 'total_inference_time_ms']},
                   success_rate_percent=100*mean(rows, 'reached_98_percent'),
                   recovery_activation_rate_percent=mean(rows, 'recovery_activation_rate_percent'),
                   him_activation_rate_percent=mean(rows, 'him_activation_rate_percent') if model == 'hybrid' else None,
                   him_activation_rate_pooled_percent=100*him/steps if model == 'hybrid' else None,
                   mean_recovery_time_ms=recovery_ms/calls if calls else None,
                   average_candidate_actions_per_recovery=sum(r['candidate_actions_evaluated'] for r in rows)/calls if calls else None,
                   average_bfs_searches_per_recovery=sum(r['bfs_searches'] for r in rows)/calls if calls else None,
                   average_decision_time_pooled_ms=sum(r['total_inference_time_ms'] for r in rows)/steps,
                   total_him_activations=him if model == 'hybrid' else None,
                   total_recovery_calls=calls)
    return summary


def evaluate_model(model, checkpoint_path, cfg, root, checkpoint='final', capture=True):
    net, metadata = load_dqn_checkpoint(checkpoint_path)
    if net.activation != 'relu':
        raise ValueError('This experiment requires ReLU checkpoints')
    with torch.no_grad():
        for _ in range(20):
            net(torch.zeros(204)).argmax().item()
    envs = read_fixed_maps(Path(cfg['maps_file']), cfg['max_steps'])
    if cfg['smoke_test']:
        envs = [pair for pair in envs if int(pair[0]) in [0, 1, 10]]
    rows, paths = [], []
    map10 = None
    for map_id, env in envs:
        metrics, trajectory = run_episode(net, env, model, capture=capture)
        rows.append(dict(model=model, map_id=int(map_id), checkpoint=checkpoint, **metrics))
        for item in trajectory:
            paths.append(dict(model=model, map_id=int(map_id), **item))
        if int(map_id) == 10:
            map10 = [dict(model=model, map_id=10, **item) for item in trajectory]
    prefix = PREFIX[model]
    result_dir = root/'results' if checkpoint == 'final' else root/'best_validation_results'
    write_csv(result_dir/f'{prefix}_100_maps_results.csv', rows)
    summary = summarize_test(model, rows, checkpoint)
    summary.update(checkpoint_path=str(checkpoint_path), checkpoint_sha256=sha256(checkpoint_path),
                   checkpoint_episode=int(metadata['episode']))
    write_csv(result_dir/f'{prefix}_100_maps_summary.csv', [summary])
    if capture:
        write_csv(result_dir/f'{prefix}_100_maps_paths.csv', paths)
        if map10 is None:
            raise ValueError('Representative map_id=10 is missing')
        suffix = {'dqn': 'dqn', 'safety': 'dqn_safety', 'safety_bfs': 'dqn_safety_bfs',
                  'hybrid': 'proposed_hybrid_dqn'}[model]
        write_csv(root/'figure_data'/f'figure4_map10_{suffix}_trajectory.csv', map10)
        if model == 'hybrid':
            write_csv(root/'figure_data'/'figure6_map10_full_trajectory.csv', map10)
            snapshots = []
            for label, step in [('Step 0', 0), ('Step 40', 40), ('Step 80', 80), ('Final Step', map10[-1]['step'])]:
                if step <= map10[-1]['step']:
                    snapshots.append(dict(label=label, requested_step=step, available=1, **map10[step]))
                else:
                    snapshots.append(dict(label=label, requested_step=step, available=0))
            write_csv(root/'figure_data'/'figure6_map10_snapshot_metrics.csv', snapshots)
    print(f"TEST {LABELS[model]} [{checkpoint}]: coverage={summary['coverage_percent']:.2f}% | "
          f"collisions={summary['collisions']:.2f} | steps={summary['steps']:.2f}", flush=True)
    return summary


def export_tables(root, summaries, cfg):
    write_csv(root/'Table_2.csv', [dict(method=s['method'], model=s['model'], checkpoint=s['checkpoint'],
              n_maps=s['n_maps'], final_coverage_percent=s['coverage_percent'], episode_length=s['steps'],
              collisions=s['collisions'], revisited_cells=s['revisit_count'],
              accumulated_reward_r_sum=s['r_sum'], reporting_reward_r_episode=s['r_episode'],
              success_rate_percent=s['success_rate_percent']) for s in summaries])
    write_csv(root/'Table_4.csv', [dict(method=s['method'], mean_episode_length=s['steps'],
              mean_revisit_count=s['revisit_count'], mean_collision_count=s['collisions'],
              him_applicable=int(s['model'] == 'hybrid'),
              him_activation_rate_percent=s['him_activation_rate_percent'],
              mean_him_recovery_time_ms=s['mean_recovery_time_ms'] if s['model'] == 'hybrid' else None)
              for s in summaries])
    timing_keys = ['average_decision_time_ms', 'him_activation_rate_percent',
                   'average_candidate_actions_per_recovery', 'average_bfs_searches_per_recovery',
                   'total_inference_time_ms']
    write_csv(root/'Table_5.csv', [dict(metric=key, **{s['model']: s[key] for s in summaries})
                                  for key in timing_keys])
    for s in summaries:
        # All three methods have raw timing data; Table 5 additionally includes pure DQN.
        prefix = 'proposed' if s['model'] == 'hybrid' else s['model']
        write_csv(root/'results'/f'table5_{prefix}_computational_cost_summary.csv', [s])
        write_csv(root/'results'/f'table5_{prefix}_computational_cost_per_map.csv',
                  read_csv(root/'results'/f"{PREFIX[s['model']]}_100_maps_results.csv"))
    figure5 = []
    for model in evaluation_models(cfg):
        fresh = model in cfg['models']
        path = root/model/'train_log.csv' if fresh else Path(cfg['baseline_run'])/'train_log.csv'
        rows = read_csv(path)
        if not fresh and cfg['smoke_test']:
            rows = rows[:2]
        normalized = []
        for row in rows:
            coverage = float(row['coverage'])
            r_episode = float(row['r_episode'] if 'r_episode' in row else row['total_reward'])
            r_sum = float(row['r_sum'] if 'r_sum' in row else row['step_reward_sum'])
            normalized.append(dict(model=model, method=LABELS[model], episode=int(row['episode']),
                                   episode_number=int(row['episode'])+1, r_sum=r_sum, r_episode=r_episode,
                                   coverage_percent=coverage*100, collisions=float(row['collisions']),
                                   steps=int(row['steps']), epsilon=float(row['epsilon'])))
        for i, row in enumerate(normalized):
            window = normalized[max(0, i-19):i+1]
            row.update(r_sum_ma20=mean(window, 'r_sum'), r_episode_ma20=mean(window, 'r_episode'),
                       coverage_percent_ma20=mean(window, 'coverage_percent'))
        figure5.extend(normalized)
    write_csv(root/'Figure_5_data.csv', figure5)
    maps = read_csv(Path(cfg['maps_file']))
    write_csv(root/'figure_data'/'map10_definition.csv', [r for r in maps if int(r['map_id']) == 10])
    dictionary = [
        ('coverage', 'fraction', 'visited free cells / all free cells'),
        ('coverage_percent', '%', '100 * coverage'),
        ('steps', 'joint decisions', 'one simultaneous action pair per step'),
        ('collisions', 'events', 'environment events; can exceed episode length'),
        ('revisit_count', 'UAV visit occurrences', 'sum(2-new_cells); includes stays and blocked moves'),
        ('r_sum', 'reward', 'sum of env.step rewards; TD learning uses these rewards'),
        ('r_episode', 'reward', 'r_sum + 300*coverage - 10*collisions - .2*steps; reporting only'),
        ('him_activation_rate_percent', '%', 'per-map 100*HIM calls/steps, then mean across maps; Hybrid only'),
        ('mean_him_recovery_time_ms', 'ms/call', 'pooled sum HIM duration / total HIM calls; not time-to-escape'),
        ('average_decision_time_ms', 'ms/decision', 'mean of per-map mean decision times; includes DQN and correction, excludes env.step'),
        ('total_inference_time_ms', 'ms/episode', 'mean across maps of sum decision durations'),
        ('average_candidate_actions_per_recovery', 'candidates/call', 'all 25 enumerated candidates, including rejected unsafe ones'),
        ('average_bfs_searches_per_recovery', 'searches/call', 'actual BFS calls; two per safe candidate; no cache'),
        ('empty numeric cell', 'not applicable', 'undefined ratio or no HIM for this model; never replaced by a fabricated zero'),
    ]
    write_csv(root/'metric_definitions.csv', [dict(field=f, unit=u, definition=d) for f, u, d in dictionary])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'runs'/'relu_three_models_800_seed42')
    parser.add_argument('--baseline-run', type=Path, default=ROOT/'runs'/'dqn_stable_800_seed42')
    parser.add_argument('--models', choices=ALL_MODELS, nargs='+', default=MODELS)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--safety-epsilon-hold', type=int, default=0,
                        help='Safety only: hold epsilon_start for this many initial episodes')
    parser.add_argument('--epsilon-hold', type=int, default=0,
                        help='Hold epsilon_start for this many initial episodes for ALL selected models')
    parser.add_argument('--replay', choices=['uniform', 'per'], default='uniform')
    parser.add_argument('--per-alpha', type=float, default=.6)
    parser.add_argument('--per-beta-start', type=float, default=.4)
    parser.add_argument('--per-beta-steps', type=int, default=None)
    args = parser.parse_args()
    if not 0 <= args.safety_epsilon_hold < EPISODES:
        parser.error('safety-epsilon-hold must be between 0 and 799')
    if args.safety_epsilon_hold and set(args.models) != {'safety'}:
        parser.error('A held epsilon experiment must use --models safety only')
    if not 0 <= args.epsilon_hold < EPISODES:
        parser.error('epsilon-hold must be between 0 and 799')
    if args.epsilon_hold and args.safety_epsilon_hold:
        parser.error('Choose common epsilon-hold OR the legacy Safety-only hold')
    if not 0 <= args.per_alpha <= 1 or not 0 <= args.per_beta_start <= 1:
        parser.error('PER alpha and beta must be in [0, 1]')
    if args.per_beta_steps is not None and args.per_beta_steps <= 0:
        parser.error('PER beta steps must be positive')
    return args


def main():
    args = parse_args()
    baseline = json.loads((args.baseline_run/'config.json').read_text(encoding='utf-8'))
    if baseline.get('activation', 'relu') != 'relu' or baseline['network'] != [204, 256, 128, 25]:
        raise ValueError('Baseline must be the 204-256-128-25 ReLU DQN')
    if baseline['episodes'] != 800:
        raise ValueError('Baseline must have completed 800 training episodes')
    cfg = {k: baseline[k] for k in ['max_steps', 'seed', 'lr', 'gamma', 'batch_size', 'capacity',
           'warmup', 'clip_norm', 'target_updates', 'validation_every', 'validation_maps', 'validation_seed',
           'threads', 'network', 'algorithm', 'loss', 'replay', 'device', 'epsilon_start', 'epsilon_decay',
           'epsilon_min', 'done_semantics', 'reporting_reward']}
    cfg.update(episodes=EPISODES, activation='relu', models=list(dict.fromkeys(args.models)),
               safety_epsilon_hold_episodes=args.safety_epsilon_hold,
               epsilon_hold_episodes=args.epsilon_hold,
               dqn_result_source='fresh_training' if 'dqn' in args.models else 'historical_baseline',
               smoke_test=args.smoke_test, baseline_run=str(args.baseline_run.resolve()),
               table_checkpoint='final_after_800', double_dqn=False,
               maps_file=str(ROOT/'results'/'maps_100_random.csv'),
               torch_version=str(torch.__version__), environment_sha256=sha256(ROOT/'environment_random.py'),
               maps_sha256=sha256(ROOT/'results'/'maps_100_random.csv'),
               baseline_checkpoint_sha256=sha256(args.baseline_run/'final_model.pth'),
               controller_sha256=sha256(ROOT/'ablation_controllers.py'),
               trainer_sha256=sha256(Path(__file__)),
               guide_start=.80, guide_end=.10, guide_decay_episodes=300, stuck_threshold=5,
               source_requirements=str(REQUIREMENTS_DOC),
               source_requirements_sha256=sha256(REQUIREMENTS_DOC) if REQUIREMENTS_DOC.exists() else None)
    if cfg['environment_sha256'] != baseline['environment_sha256']:
        raise ValueError('Environment differs from baseline run')
    if cfg['torch_version'] != baseline['torch_version']:
        raise ValueError('PyTorch version differs from baseline run; use original experiment environment')
    if args.smoke_test:
        cfg.update(episodes=2, max_steps=40, warmup=64, target_updates=5,
                   validation_every=1, validation_maps=2, table_checkpoint='smoke_test_only')
    if args.replay == 'per':
        cfg.update(replay='proportional_PER', per_alpha=args.per_alpha,
                   per_beta_start=args.per_beta_start,
                   per_beta_steps=args.per_beta_steps or cfg['episodes']*cfg['max_steps'],
                   per_priority_epsilon=1e-6,
                   per_source_sha256=sha256(ROOT/'per_replay.py'),
                   per_tree_source_sha256=sha256(ROOT/'dqn_per'/'prioritized_replay.py'))
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root/'experiment_config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    write_csv(root/'training_config.csv', [dict(parameter=k, value=json.dumps(v, ensure_ascii=False)) for k, v in cfg.items()])
    for model in cfg['models']:
        train_model(model, cfg, root/model)
    # All training ends before sequential timing/evaluation to reduce CPU contention.
    summaries = []
    for model in evaluation_models(cfg):
        fresh = model in cfg['models']
        checkpoint_dir = root/model if fresh else args.baseline_run
        summaries.append(evaluate_model(model, checkpoint_dir/'final_model.pth', cfg, root))
        if fresh:
            evaluate_model(model, checkpoint_dir/'best_validation_model.pth', cfg, root,
                           checkpoint='best_validation', capture=False)
    export_tables(root, summaries, cfg)
    write_csv(root/'manifest.csv', [dict(path=str(p.relative_to(root)), bytes=p.stat().st_size,
              sha256=sha256(p)) for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'manifest.csv'])
    print('COMPLETED: '+str(root), flush=True)


if __name__ == '__main__':
    main()

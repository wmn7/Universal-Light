"""Connect the TSL rules to the saved UniTSA model, inside SUMO.

    python -m tsl.sumo_agent          first route of each test network
    python -m tsl.sumo_agent --all    every test route

Needs SUMO, TSHub, torch and stable-baselines3. Run from the project root.
"""
import csv
import os
import sys
from collections import Counter

import numpy as np

from . import TSLError, compile_file
from .evaluator import decide
from .sumo_test import snapshot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'sumo_datasets')
MODEL = os.path.join(ROOT, 'save_models', 'last_rl_model.zip')

# TSHub next_or_not: 1 keeps the phase, 0 changes it
KEEP, CHANGE = 1, 0
YELLOW = 3


def choose(mode, rules, values, ask_model):
    """Return (action, who decided). mode: 'ai', 'rules', 'both' or 'fixed'.

    Requires: mode is one of 'ai', 'rules', 'both', 'fixed'; values is a mapping holding the
              nine metrics (plain dict or read-only mapping) unless mode is 'ai' or 'fixed';
              ask_model is a zero-arg callable returning KEEP or CHANGE when called.
    Effects: none, except ask_model() is called only when the model decides.
    Returns: (KEEP or CHANGE, 'model' | 'rules' | 'fixed').
    Raises: TSLError from decide() if rules/values are invalid when mode is 'rules' or 'both'.
    """
    if mode == 'ai':
        return ask_model(), 'model'
    if mode == 'fixed':
        return CHANGE, 'fixed'      # same as eval_baseline.py: change at every decision
    decision = decide(rules, values)['actions']
    if 'change' in decision:
        return CHANGE, 'rules'
    if 'defer' in decision and mode == 'both':
        return ask_model(), 'model'
    return KEEP, 'rules'          # keep, extend, or defer without a model


def plain_metrics(values):
    """Copy of values with numpy scalars turned into plain Python numbers and bools.

    Requires: values is a mapping of metric name to metric value.
    Effects: none (values is not modified).
    Returns: fresh dict with np.generic values unwrapped via .item(); other values preserved as-is.
    Raises: nothing.
    """
    return {name: value.item() if isinstance(value, np.generic) else value
            for name, value in values.items()}


def to_event(step, junction_id, outcome, action, source):
    """The runtime Event for what was actually done at one decision.

    Requires: step is an int >= 0; junction_id is a non-empty str; outcome is decide()'s result
              or None when rules were not asked; action is KEEP or CHANGE; source is 'rules', 'model', or 'fixed'.
    Effects: none.
    Returns: an Event capturing winner, actions, and source.
    Raises: ValueError if Event invariants fail; ImportError if runtime.event_log is unavailable.
    """
    from runtime.event_log import Event
    if source == 'rules':
        return Event(step, junction_id, outcome['winner'], outcome['actions'], 'rules')
    winner = outcome['winner'] if source == 'model' and outcome is not None else None
    return Event(step, junction_id, winner, ['change' if action == CHANGE else 'keep'], source)


def run(mode, name, scenario, net, route, rules, model):
    """Run one 3600s SUMO episode for a single net/route in the given control mode.

    Requires: mode in ('fixed', 'ai', 'rules', 'both'); name is the dataset folder name;
              scenario has 'tls_id' and 'sumocfg'; model is a loaded PPO model unless mode is 'fixed' or 'rules';
              SUMO and TSHub are available.
    Effects: prints progress to stderr, runs and closes a SUMO simulation.
    Returns: (mean_waiting_time_seconds, who_counter, fired_rules_counter).
    Raises: TSLError if rule evaluation fails; Exception if SUMO or model execution fails.
    """
    print(f'  running {mode:5} on {name}/{net}/{route} ...', file=sys.stderr, flush=True)
    from sumo_env.base_wrapper import base_wrapper
    from sumo_env.tsc_env import TSCEnvironment

    tls = scenario['tls_id']
    tsc = TSCEnvironment(sumo_cfg=os.path.join(DATA, name, 'env', scenario['sumocfg']),
                         num_seconds=3600, tls_ids=[tls],
                         tls_action_type='next_or_not', use_gui=False)
    env = base_wrapper(env=tsc, root_folder=DATA,
                       env_dict={name: dict(scenario, nets=[net], routes=[route])})
    try:
        observation, _ = env.reset()
        sumo = tsc.tsc_env.sumo
        lanes = [link[0][0] if link else None
                 for link in sumo.trafficlight.getControlledLinks(tls)]
        phase_time, done, waits, who = 0, False, [], Counter()
        fired = Counter()            # which rule decided, so you can see what the rules actually do
        while not done:
            def ask_model():
                frames = np.broadcast_to(observation, (5, 12, 7)).astype(np.float32)
                return int(model.predict(frames, deterministic=True)[0])

            values = None
            if mode in ('rules', 'both'):
                state = sumo.trafficlight.getRedYellowGreenState(tls)
                values = snapshot(sumo, lanes, state, phase_time)
                winner = decide(rules, values)['winner']
                fired[winner] += 1
            action, source = choose(mode, rules, values, ask_model)
            who[source] += 1
            observation, _, truncated, finished, _ = env.step(action)
            seconds = env.info_avg_waiting_time      # one value per simulated second
            waits += seconds
            phase_time = len(seconds) - YELLOW if action == CHANGE else phase_time + len(seconds)
            done = bool(np.all(finished) or np.all(truncated))
    finally:
        env.close()
    return float(np.mean(waits)), who, fired


def format_report(rows, fired, all_rules):
    """Build the readable report text. rows: list of dicts, fired: {mode: Counter}.

    Requires: rows is a non-empty list of per-route metric dicts with keys network, route, fixed, ai, rules, both, share;
              fired maps 'rules' and 'both' to rule-count mappings; all_rules lists rule names.
    Effects: none.
    Returns: formatted multi-line comparison report string.
    Raises: KeyError or ZeroDivisionError if rows is empty or missing required keys.
    """
    out = ['TSL RESULTS: fixed time vs AI vs rules vs AI + rules', '=' * 40,
           'Number = average waiting time in seconds per vehicle. LOWER IS BETTER.',
           '  Fixed time = the light changes at every decision (the eval_baseline.py baseline)',
           '  AI only    = the saved UniTSA model decides every time',
           '  Rules only = the TSL rules decide; a "defer" has no AI to ask, so the light is held',
           '  AI + rules = the rules decide first; on "defer" the AI decides',
           '  AI share   = % of decisions the AI made in the AI + rules run', '',
           'PER ROUTE', '-' * 9,
           f"{'Network':<10}{'Route':>6}{'Fixed':>10}{'AI only':>10}{'Rules only':>12}{'AI + rules':>12}{'AI share':>10}{'Best':>14}"]
    for r in rows:
        best = min(('Fixed', r['fixed']), ('AI only', r['ai']), ('Rules only', r['rules']),
                   ('AI + rules', r['both']), key=lambda t: t[1])[0]
        out.append(f"{r['network']:<10}{r['route']:>6}{r['fixed']:>10.2f}{r['ai']:>10.2f}{r['rules']:>12.2f}"
                   f"{r['both']:>12.2f}{r['share']:>9.0%}{best:>15}")
    out += ['', 'AVERAGE PER NETWORK', '-' * 19,
            f"{'Network':<10}{'Routes':>6}{'Fixed':>10}{'AI only':>10}{'Rules only':>12}{'AI + rules':>12}{'AI share':>10}"]
    for network in dict.fromkeys(r['network'] for r in rows):
        group = [r for r in rows if r['network'] == network]
        mean = lambda key: sum(r[key] for r in group) / len(group)
        out.append(f"{network:<10}{len(group):>6}{mean('fixed'):>10.2f}{mean('ai'):>10.2f}{mean('rules'):>12.2f}"
                   f"{mean('both'):>12.2f}{mean('share'):>9.0%}")
    lower = sum(r['both'] < r['ai'] for r in rows)
    same = sum(r['both'] == r['ai'] for r in rows)
    out += ['', f"AI + rules vs AI only: lower on {lower} of {len(rows)} routes, "
                f"equal on {same}, higher on {len(rows) - lower - same}.",
            'Differences under about 0.1 s are within run-to-run variation.', '',
            'WHICH RULES DECIDED (total decisions over all routes)', '-' * 53,
            f"{'Rule':<18}{'Rules only':>12}{'AI + rules':>12}"]
    for rule in all_rules:
        a, b = fired['rules'].get(rule, 0), fired['both'].get(rule, 0)
        out.append(f"{rule:<18}{a:>12}{b:>12}" + ('   <- never won' if a == b == 0 else ''))
    out += ['', 'Note: low waiting time can come from switching phases very often, which is how the',
            'saved model behaves, so a low number is not by itself proof of better real-world control.']
    return '\n'.join(out)


def main(argv):
    """Compile TSL files, run all modes across test routes, and save comparison outputs.

    Requires: argv is a sequence of CLI flags (supports '--all'); SUMO, TSHub, torch, SB3, and saved model exist.
    Effects: runs SUMO simulations, prints report to stdout, writes results/results_summary.txt and results/results.csv.
    Returns: None.
    Raises: SystemExit on TSLError during compilation; Exception if model/SUMO execution fails.
    """
    from loguru import logger
    from stable_baselines3 import PPO
    logger.remove()      # tshub logs every simulated second; eval_model.py silences it the same way

    try:
        rules = compile_file(os.path.join(HERE, 'examples', 'rules.tsl'))['rules']
        config = compile_file(os.path.join(HERE, 'examples', 'unitsa.tsl'), DATA)
    except TSLError as error:
        sys.exit(f'TSL error:\n{error}')
    # The saved file contains training-only functions pickled on another computer,
    # which can crash Python when loaded. Replace them: predicting never uses them.
    model = PPO.load(MODEL, device='cpu', custom_objects=dict(
        learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2))
    rows, fired = [], {'rules': Counter(), 'both': Counter()}
    for name, scenario in config['datasets']['test'].items():
        routes = scenario['routes'] if '--all' in argv else scenario['routes'][:1]
        for net in scenario['nets']:
            for route in routes:
                results = {mode: run(mode, name, scenario, net, route, rules, model)
                           for mode in ('fixed', 'ai', 'rules', 'both')}
                for mode in fired:
                    fired[mode].update(results[mode][2])
                who = results['both'][1]
                rows.append(dict(network=name.replace('test_', '').replace('_34', ''),
                                 route=route.split('.')[0],
                                 fixed=results['fixed'][0], ai=results['ai'][0], rules=results['rules'][0],
                                 both=results['both'][0], share=who['model'] / sum(who.values())))
                print(f"  done {name}/{net} route {route}", file=sys.stderr, flush=True)
    report = format_report(rows, fired, [rule.name for rule in rules])
    print(report)
    out_dir = os.path.join(ROOT, 'results')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'results_summary.txt'), 'w') as handle:
        handle.write(report + '\n')
    with open(os.path.join(out_dir, 'results.csv'), 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {os.path.join(out_dir, 'results_summary.txt')} and results.csv", file=sys.stderr)


if __name__ == '__main__':
    main(sys.argv[1:])

"""Run the TSL rules inside the real SUMO simulator on the training networks.

    python -m tsl.sumo_test            one route file per network
    python -m tsl.sumo_test --all      every training route file
    python -m tsl.sumo_test --gui      watch the first network

Needs SUMO with the SUMO_HOME environment variable set. TSHub is not needed.
"""
import os
import sys

from . import compile_file
from .evaluator import decide

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'sumo_datasets')

SECONDS = 3600
STEP = 5             # a decision every 5 seconds
YELLOW = 3           # seconds of yellow when the phase changes
FIXED_GREEN = 30     # baseline: change every 30 seconds
VEHICLE_SPACE = 7.5  # metres one queued vehicle takes
NS_EDGES = ('-E2', '-E3')


def load_sumo():
    """Requires: SUMO_HOME points to a SUMO installation with tools/ or traci/sumolib are on sys.path.
    Effects: appends $SUMO_HOME/tools to sys.path when SUMO_HOME is set.
    Returns: (traci_module, checkBinary_callable).
    Raises: SystemExit if traci or sumolib cannot be imported.
    """
    home = os.environ.get('SUMO_HOME')
    if home:
        sys.path.append(os.path.join(home, 'tools'))
    try:
        import traci
        from sumolib import checkBinary
    except ImportError:
        sys.exit('SUMO Python tools not found. Set SUMO_HOME to your SUMO folder.')
    return traci, checkBinary


def green_phases(states):
    """Phases that give green to someone and contain no yellow.

    Requires: states is a sequence of SUMO signal-state strings.
    Effects: none.
    Returns: deduplicated list of signal-state strings containing 'g'/'G' and no 'y'/'Y' in first-seen order.
    Raises: nothing.
    """
    greens = [s for s in states if 'y' not in s.lower() and 'g' in s.lower()]
    return list(dict.fromkeys(greens))


def yellow_between(old, new):
    """Requires: old and new are equal-length SUMO signal-state strings.
    Effects: none.
    Returns: transition state string with 'y' wherever a green signal ('G'/'g') stops being green.
    Raises: nothing.
    """
    return ''.join('y' if a in 'Gg' and b not in 'Gg' else a for a, b in zip(old, new))


def snapshot(traci, lanes, state, phase_time):
    """Read SUMO and build the values the rules use.

    Requires: traci is an active TraCI connection; lanes aligns with state; phase_time is a non-negative number.
    Effects: reads lane and vehicle metrics from TraCI without stepping or mutating simulation state.
    Returns: dict mapping the nine TSL metric names to plain Python floats/ints and booleans.
    Raises: Exception if TraCI queries fail.
    """
    green = {lane for lane, s in zip(lanes, state) if lane and s == 'G'}
    every = set(filter(None, lanes))

    def occupancy(group):
        if not group:
            return 0.0
        values = [min(traci.lane.getLastStepVehicleNumber(l) * VEHICLE_SPACE
                      / traci.lane.getLength(l), 1.0) for l in group]
        return sum(values) / len(values)

    ns = {l for l in every if l.rsplit('_', 1)[0] in NS_EDGES}
    vehicles = [v for l in every for v in traci.lane.getLastStepVehicleIDs(l)]
    waits = [traci.vehicle.getWaitingTime(v) for v in vehicles]
    emergencies = [traci.vehicle.getLaneID(v) for v in vehicles
                   if traci.vehicle.getVehicleClass(v) == 'emergency']
    return dict(
        phase_time=phase_time,
        avg_wait=sum(waits) / len(waits) if waits else 0.0,
        green_occupancy=occupancy(green), red_occupancy=occupancy(every - green),
        ns_occupancy=occupancy(ns), ew_occupancy=occupancy(every - ns),
        ns_green=len(green & ns) > len(green - ns),
        emergency_on_green=any(l in green for l in emergencies),
        emergency_on_red=any(l in every - green for l in emergencies))


def simulate(traci, binary, net, route, tls, rules=None):
    """rules=None runs the fixed-time baseline.

    Requires: traci is SUMO's TraCI module; binary is a sumo/sumo-gui executable path;
              net and route are valid XML paths; tls is a traffic light ID with >= 2 green phases;
              rules is None or a sequence of checked Rule objects.
    Effects: starts, steps for SECONDS (3600s), and closes a SUMO simulation.
    Returns: {'wait': mean_halting_vehicles_per_departed, 'arrived': total_arrived_vehicles}.
    Raises: ValueError if fewer than 2 green phases exist; TSLError if rule evaluation fails.
    """
    traci.start([binary, '-n', net, '-r', route, '--no-step-log', 'true',
                 '--no-warnings', 'true', '--seed', '42', '--start', 'true',
                 '--quit-on-end', 'true'])
    try:
        logic = traci.trafficlight.getAllProgramLogics(tls)[0]
        phases = green_phases([p.state for p in logic.phases])
        if len(phases) < 2:
            raise ValueError(f'{net}: fewer than two green phases')
        links = traci.trafficlight.getControlledLinks(tls)
        lanes = [link[0][0] if link else None for link in links]
        current, phase_time, yellow = 0, 0, 0
        stopped, departed, arrived = 0, 0, 0
        traci.trafficlight.setRedYellowGreenState(tls, phases[current])
        for now in range(SECONDS):
            if now and now % STEP == 0 and not yellow:
                if rules is None:
                    change = phase_time >= FIXED_GREEN
                else:
                    values = snapshot(traci, lanes, phases[current], phase_time)
                    change = 'change' in decide(rules, values)['actions']
                if change:
                    following = (current + 1) % len(phases)
                    traci.trafficlight.setRedYellowGreenState(
                        tls, yellow_between(phases[current], phases[following]))
                    current, phase_time, yellow = following, 0, YELLOW
            traci.simulationStep()
            if yellow:
                yellow -= 1
                if not yellow:
                    traci.trafficlight.setRedYellowGreenState(tls, phases[current])
            else:
                phase_time += 1
            departed += traci.simulation.getDepartedNumber()
            arrived += traci.simulation.getArrivedNumber()
            stopped += sum(traci.edge.getLastStepHaltingNumber(e)
                           for e in {l.rsplit('_', 1)[0] for l in lanes if l})
    finally:
        traci.close()
    return dict(wait=stopped / max(departed, 1), arrived=arrived)


def main(argv):
    """Requires: argv is a sequence of CLI flags (supports '--all' and '--gui'); SUMO is installed.
    Effects: compiles TSL examples, runs fixed-time vs TSL SUMO simulations, and prints summary table.
    Returns: None.
    Raises: SystemExit if SUMO tools are missing; TSLError if example TSL files fail to compile.
    """
    traci, check_binary = load_sumo()
    binary = check_binary('sumo-gui' if '--gui' in argv else 'sumo')
    rules = compile_file(os.path.join(HERE, 'examples', 'rules.tsl'))['rules']
    config = compile_file(os.path.join(HERE, 'examples', 'unitsa.tsl'), DATA)
    print(f"{'network':34}{'route':12}{'fixed wait':>11}{'TSL wait':>10}{'fixed done':>12}{'TSL done':>10}")
    for name, scenario in config['datasets']['train'].items():
        routes = scenario['routes'] if '--all' in argv else scenario['routes'][:1]
        for net in scenario['nets']:
            for route in routes:
                paths = (os.path.join(DATA, name, 'env', net), os.path.join(DATA, name, 'routes', route))
                fixed = simulate(traci, binary, *paths, scenario['tls_id'])
                tsl = simulate(traci, binary, *paths, scenario['tls_id'], rules)
                print(f"{name + '/' + net:34}{route:12}{fixed['wait']:>10.1f}s{tsl['wait']:>9.1f}s"
                      f"{fixed['arrived']:>12}{tsl['arrived']:>10}", flush=True)
                if '--gui' in argv:
                    return


if __name__ == '__main__':
    main(sys.argv[1:])

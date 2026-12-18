"""Read-only simulator capacity snapshot with explicit measured-condition replay."""
from .alioth_demo import scenarios
from .alioth_rank import rank


def preview(family, scenario_id, nodes, assignments, cpu, mem_mb, predict=None):
    items = scenarios()
    if not 0 <= scenario_id < len(items):
        raise ValueError('Unknown scenario')
    s = items[scenario_id]
    by_name = {n['name']: n for n in nodes}
    conditions = {c['node']: c['features'] for c in s['candidates']}
    if not assignments or not set(assignments) <= set(by_name):
        raise ValueError('Unknown or missing simulator nodes')
    if not set(assignments.values()) <= set(conditions):
        raise ValueError('Unknown replay condition')
    candidates = []
    for name, condition in assignments.items():
        n = by_name[name]
        eligible = (n['requested']['cpu'] + cpu <= n['allocatable']['cpu'] + 1e-9
                    and n['requested']['mem_mb'] + mem_mb <= n['allocatable']['mem_mb'])
        candidates.append(dict(node=name, eligible=eligible, features=conditions[condition]))
    result = rank(family, candidates, predict=predict)
    return {**result, 'mode':'simulator_capacity_replay_preview', 'placement_performed':False,
            'scenario_id':scenario_id, 'assignments':assignments, 'candidates':candidates,
            'observed':{n:s['observed'][c] for n,c in assignments.items()},
            'condition_source':'explicit_replay_not_live_telemetry'}

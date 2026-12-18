"""Measured lookup for local scheduling; never fabricate missing coverage."""
import json
import math
from statistics import median


def costs(rows, workload, load, nodes, pods, category=None):
    result = {}
    for name, node in nodes.items():
        neighbours = sorted(p['workload'] for p in pods if p['node'] == name)
        if category:
            matches = [r['ratio'] for r in rows if r['category'] == category and abs(r['load_frac']-load)<1e-6 and r['mode'] == ('co' if neighbours else 'solo')]
        else:
            matches = [r['slowdown'] for r in rows if r['target']==workload and r['node_type']==node['instance_type'] and abs(r['load_frac']-load)<1e-6 and sorted(json.loads(r['neighbours']))==neighbours]
        if not matches or any(not math.isfinite(x) or x<=0 for x in matches):
            raise ValueError(f'No valid dataset coverage for {name}: {workload}, load {load}, neighbours {neighbours}')
        result[name] = median(matches)
    return result

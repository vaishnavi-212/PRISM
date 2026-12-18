import httpx

from prism_core.settings import get_settings
from prism_ml.alioth_demo import scenarios
from prism_ml.alioth_sim import preview

r = httpx.get(get_settings().simcluster_url.rstrip('/') + '/nodes', timeout=10)
r.raise_for_status()
nodes = r.json()
assert len(nodes) >= 2, 'Need two simulator nodes'
s = scenarios()[0]
assignments = {n['name']: c['node'] for n,c in zip(nodes,s['candidates'], strict=False)}
for family in 'ABCD':
    result = preview(family, 0, nodes, assignments, 0.01, 1)
    assert not result['placement_performed']
    assert result['recommended_node'] is not None, 'Free simulator capacity required'
    assert result['recommended_node'] == result['ranked'][0]['node']
    blocked = preview(family, 0, nodes, assignments, 100000, 100000)
    assert blocked['recommended_node'] is None
    print(f'{family}: simulator preview passed')
print('Simulator capacity and replay checks passed')

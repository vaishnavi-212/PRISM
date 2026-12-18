"""Local Compose integration test; uses seeded demo accounts only."""
import os

import httpx

base = os.getenv('PRISM_API_URL', 'http://api:8000') + '/api/v1'
with httpx.Client(base_url=base, timeout=90) as client:
    def call(method, path, status=200, **kwargs):
        r = client.request(method, path, **kwargs)
        assert r.status_code == status, (method, path, r.status_code, r.text[:500])
        return r.json()

    def login(role):
        token = call('POST', '/auth/login', json={'email':f'{role}@prism.local', 'password':os.getenv(f'PRISM_{role.upper()}_PASSWORD', f'{role}-pass')})['access_token']
        return {'Authorization':f'Bearer {token}'}

    call('GET', '/alioth/models', status=401)
    viewer = login('viewer')
    researcher = login('researcher')
    call('PUT', '/alioth/selection', status=403, headers=viewer, json={'family':'C'})
    catalog = call('GET', '/alioth/models', headers=viewer)
    assert set(catalog['families']) == set('ABCD') and not catalog['scheduler_compatible']
    original = call('GET', '/alioth/selection', headers=viewer)['family']
    scenarios = call('GET', '/alioth/demo/scenarios', headers=viewer)
    assert scenarios
    scenario = scenarios[0]
    nodes = httpx.get('http://simcluster:8000/nodes', timeout=10).raise_for_status().json()
    assert len(nodes) >= 2
    assignments = {n['name']:c['node'] for n,c in zip(nodes,scenario['candidates'], strict=False)}
    body = {'scenario_id':scenario['id'],'assignments':assignments,'cpu':0.01,'mem_mb':1}
    try:
        for family in 'ABCD':
            call('PUT', '/alioth/selection', headers=researcher, json={'family':family})
            assert call('GET', '/alioth/selection', headers=viewer)['family'] == family
            replay = call('POST', f"/alioth/demo/{scenario['id']}", headers=researcher)
            assert replay['family'] == family and not replay['placement_performed']
            result = call('POST', '/alioth/simulator/preview', headers=researcher, json=body)
            assert result['family'] == family and not result['placement_performed']
            assert result['ranked'] and result['recommended_node'] == result['ranked'][0]['node'], 'Free simulator capacity required'
            print(f'{family}: authenticated API and selection passed')
        call('POST', '/alioth/simulator/preview', status=422, headers=researcher, json={**body,'assignments':{'unknown-node':'node-1'}})
        call('POST', '/alioth/demo/-1', status=422, headers=researcher)
    finally:
        call('PUT', '/alioth/selection', headers=researcher, json={'family':original})
    print('Backend API integration checks passed; original selection restored')

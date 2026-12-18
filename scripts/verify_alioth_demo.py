from prism_ml.alioth_demo import scenarios, replay
from prism_ml.alioth import FAMILIES
items = scenarios()
assert items, 'No replay scenarios'
for family in FAMILIES:
    result = replay(family, 0)
    assert len(result['ranked']) == 2
    assert result['recommended_node'] in result['observed']
    assert not result['placement_performed']
    print(f'{family}: replay passed')
print('Measured-condition replay checks passed')

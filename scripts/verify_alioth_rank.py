import numpy as np
import pandas as pd

from prism_ml import alioth
from prism_ml.alioth_rank import rank

# Use observed test conditions, not fabricated simulator telemetry.
df = pd.read_csv(alioth.ROOT / 'prism_alioth_improved.csv')
split = np.load(alioth.ROOT / 'prism_dataset_split.npz')
df = df.iloc[split['test']]
cols = alioth.load('C')['input_features']
for _, block in df.groupby(['application','workload','source']):
    block = block.dropna(subset=cols)
    if len(block) >= 2 and len(block[ [c for c in cols if c not in ('stress_type','stress_intensity')] ].drop_duplicates()) == 1:
        break
else:
    raise RuntimeError('No compatible test conditions')
candidates = [{'node':f'candidate-{i}', 'eligible':True,'features':row[cols].to_dict()} for i,(_,row) in enumerate(block.head(3).iterrows())]
for family in alioth.FAMILIES:
    result = rank(family,candidates)
    assert len(result['ranked']) == len(candidates)
    assert result['recommended_node'] == result['ranked'][0]['node']
    assert not result['scheduler_compatible']
    print(family, result)
assert rank('C',[dict(candidates[0],eligible=False)])['recommended_node'] is None
print('Experimental ranking checks passed')

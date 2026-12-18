"""Measured-condition replay, not a live cluster simulation."""
import numpy as np
import pandas as pd

from . import alioth
from .alioth_rank import rank


def scenarios():
    df = pd.read_csv(alioth.ROOT / 'prism_alioth_improved.csv')
    with np.load(alioth.ROOT / 'prism_dataset_split.npz') as split:
        df = df.iloc[split['test']]
    cols = [c for c in df if c.startswith('baseline_')] + ['application','source']
    out = []
    for _, block in df.groupby(cols, dropna=False, sort=True):
        block = block.drop_duplicates(['stress_type','stress_intensity'])
        if len(block) < 2:
            continue
        # Fixed ordering independent of measured slowdown.
        block = block.sort_values(['stress_type','stress_intensity']).iloc[:2]
        candidates, observed = [], {}
        for i, (_, row) in enumerate(block.iterrows(), 1):
            node = f'node-{i}'
            features = {c: (None if pd.isna(row[c]) else row[c]) for c in cols + ['stress_type','stress_intensity']}
            candidates.append({'node':node,'eligible':True,'features':features})
            observed[node] = float(row['slowdown'])
        out.append({'id':len(out),'application':str(block.iloc[0]['application']), 'workload':str(block.iloc[0]['workload']), 'candidates':candidates,'observed':observed})
    return out


def replay(family, scenario_id):
    items = scenarios()
    if not 0 <= scenario_id < len(items):
        raise ValueError('Unknown scenario')
    s = items[scenario_id]
    result = rank(family, s['candidates'])
    return {**result,'scenario_id':scenario_id,'candidates':s['candidates'],'observed':s['observed'],'mode':'measured_condition_replay','placement_performed':False}

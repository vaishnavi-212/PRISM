"""Offline Alioth inference; deliberately separate from the P99 scheduler contract."""
import json
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).with_name('alioth_artifacts')
FAMILIES = ('A', 'B', 'C', 'D')
TARGET = 'median_condition_slowdown'

@lru_cache(maxsize=4)
def load(family):
    if family not in FAMILIES:
        raise ValueError('Unknown model family')
    import sklearn
    if sklearn.__version__ != '1.6.1':
        raise RuntimeError('Alioth artifacts require scikit-learn 1.6.1')
    suffix = 'C_preprocessor' if family == 'C' else family + '_improved'
    bundle = joblib.load(ROOT / f'prism_model_{suffix}.joblib')
    if family == 'C':
        import torch

        from .alioth_artifacts.prism_graph_model import PrismGraphModel
        ck = torch.load(ROOT / 'prism_model_C_improved.pt', map_location='cpu', weights_only=True)
        model = PrismGraphModel(ck['victim_dim'], ck['neighbor_dim'], ck['hidden_dim'])
        model.load_state_dict(ck['model_state_dict'])
        bundle['model'] = model.eval()
    return bundle

def predict(family, rows):
    b = load(family)
    columns = b['input_features']
    pre = b['preprocessor']
    for row in rows:
        if set(row) != set(columns):
            raise ValueError('Input must contain exactly the Alioth feature columns')
        for c in columns:
            v = row[c]
            if c.startswith('baseline_') or c == 'stress_intensity':
                if v is None and c.startswith('baseline_') and c != 'baseline_latency':
                    continue
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f'Invalid numeric feature: {c}')
                if c in ('stress_intensity', 'baseline_latency') and v <= 0:
                    raise ValueError(f'{c} must be positive')
            elif not isinstance(v, str):
                raise ValueError(f'Invalid category: {c}')
        cats = pre.named_transformers_['categorical'].categories_
        for c, allowed in zip(('application','stress_type','source'), cats, strict=False):
            if row[c] not in allowed:
                raise ValueError(f'Unsupported category: {c}')
    x = pre.transform(pd.DataFrame(rows, columns=columns))
    extra = {}
    if family == 'A':
        names = b['transformed_feature_names']
        si = [i for i,n in enumerate(names) if n.startswith('numeric__baseline_')]
        pi = [i for i,n in enumerate(names) if n == 'numeric__stress_intensity' or n.startswith('categorical__stress_type_')]
        x = np.column_stack([x]+[x[:,i]*x[:,j] for i in si for j in pi])
        log = b['model'].predict(b['scaler'].transform(x))
    elif family == 'B':
        log = b['models'][.5].predict(x)
        extra = {f'q{int(q*100)}': np.exp(b['models'][q].predict(x)) for q in (.9,.95)}
    elif family == 'C':
        import torch
        x = b['scaler'].transform(x)
        with torch.inference_mode():
            log = b['model'](torch.tensor(x[:,b['victim_indices']],dtype=torch.float32),torch.tensor(x[:,b['neighbor_indices']],dtype=torch.float32).unsqueeze(1)).numpy().ravel()
    else:
        log, std = b['model'].predict(b['scaler'].transform(x), return_std=True)
        extra = {'lower_95':np.exp(log-1.96*std),'upper_95':np.exp(log+1.96*std)}
    values = np.exp(log)
    if not all(np.isfinite(v).all() for v in [values,*extra.values()]):
        raise ValueError('Nonfinite prediction; input outside usable range')
    return [{'family':family,'target':TARGET,'slowdown':float(v),'uncertainty_calibrated':False,**{k:float(a[i]) for k,a in extra.items()}} for i,v in enumerate(values)]

def catalog():
    meta = json.loads((ROOT/'prism_model_metadata.json').read_text())
    return {'metadata':meta,'families':list(FAMILIES),'results':pd.read_csv(ROOT/'prism_final_model_results.csv').to_dict('records'),'scheduler_compatible':False}

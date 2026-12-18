"""Run with PYTHONPATH=src python scripts/verify_alioth.py."""
import numpy as np
import pandas as pd

from prism_ml import alioth

root = alioth.ROOT
frame = pd.read_csv(root/'prism_alioth_improved.csv')
idx = np.load(root/'prism_dataset_split.npz')['test']
expected = pd.read_csv(root/'prism_test_predictions.csv')
np.testing.assert_allclose(frame.iloc[idx].slowdown, expected.actual_slowdown)
for family in alioth.FAMILIES:
    cols = alioth.load(family)['input_features']
    rows = frame.iloc[idx][cols].astype(object)
    rows = rows.where(pd.notna(rows), None).to_dict('records')
    actual = [p['slowdown'] for p in alioth.predict(family, rows)]
    np.testing.assert_allclose(actual,expected['model_'+family],rtol=1e-4,atol=1e-5)
    print(f'{family}: all {len(idx)} predictions reproduced')

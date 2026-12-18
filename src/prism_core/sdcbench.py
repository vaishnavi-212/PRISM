"""Scenario-level research replay, separate from PRISM feature-based models."""
import io
import math
import re
import statistics
import zipfile

PATTERN = re.compile(r'(?:^|/)Interference/(CPU-intensive|Memory-intensive|Symbiotic|Hybrid-contention)/(solo|co|iso)/(10|50|100)\.txt$')


def parse_archive(data):
    groups = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for item in archive.infolist():
            match = PATTERN.search(item.filename)
            if not match:
                continue
            category, mode, load = match.groups()
            if category == 'Hybrid-contention':
                continue  # six columns; semantics not established
            key = (category, int(load), mode)
            if key in groups or item.file_size > 1000000:
                raise ValueError('Duplicate or oversized measurement file')
            values = [float(line) for line in archive.read(item).decode('utf-8').splitlines() if line.strip()]
            if not values or any(not math.isfinite(v) for v in values):
                raise ValueError('Expected positive finite scalar measurements')
            excluded = sum(v <= 0 for v in values)
            values = [v for v in values if v > 0]
            if not values:
                raise ValueError('No positive measurements')
            groups[key] = {'excluded': excluded, 'mean': statistics.mean(values), 'median': statistics.median(values), 'samples': len(values)}
    rows = []
    for category, load, mode in sorted(groups):
        if mode != 'solo':
            continue
        if (category, load, 'co') not in groups:
            continue
        rows.append({'category': category, 'load': load, 'modes': {m: groups[category, load, m] for m in ('solo','co','iso') if (category, load, m) in groups}})
    if not rows:
        raise ValueError('No paired scalar scenarios found')
    return rows


def rank(row, modes):
    baseline = row['modes']['solo']['mean']
    candidates = [{'node': node, 'mode': mode, 'mean': row['modes'][mode]['mean'], 'ratio': row['modes'][mode]['mean']/baseline} for node, mode in modes.items() if mode in row['modes']]
    if len(candidates) != len(modes) or not candidates:
        raise ValueError('Unsupported scenario')
    return sorted(candidates, key=lambda c: (c['ratio'], c['node']))

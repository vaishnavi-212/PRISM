import time

import numpy as np


def evaluate(model, frame):
    y = frame.slowdown.to_numpy()
    pred = model.predict(frame)
    err = abs(pred - y)
    decisions = []
    for _, block in frame.assign(pred=pred).groupby(["gpu", "victim"]):
        if len(block) < 2:
            continue
        chosen = block.loc[block.pred.idxmin(), "slowdown"]
        decisions.append([chosen, block.slowdown.mean(), chosen - block.slowdown.min()])
    chosen, random_expected, regret = np.mean(decisions, axis=0)
    timings = []
    sample = frame.iloc[:1]
    for _ in range(12):
        start = time.perf_counter()
        model.predict(sample)
        timings.append((time.perf_counter() - start) * 1000)
    return dict(mae=float(err.mean()), rmse=float(np.mean(err**2)**0.5),
                p95_error=float(np.quantile(err, .95)), log_mae=float(abs(np.log(pred / y)).mean()),
                worst_gpu_mae=float(frame.assign(error=err).groupby("gpu").error.mean().max()),
                replay_groups=len(decisions), chosen=float(chosen), uniform=float(random_expected),
                regret=float(regret), warm_ms=float(np.median(timings)))


def score(m):
    return m["mae"] + .2 * m["worst_gpu_mae"] + .2 * m["p95_error"] + m["regret"]

import argparse
import fcntl
import io
import json
import os
import resource
import subprocess
import sys
import time
import traceback
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

from .data import FEATURES, ROOT, SHA, SOURCE, acquire, atomic, digest, prepare, save
from .ranking import CONTRACT, code_hash, load, rank, runtime


def dataset(report):
    frame, excluded = prepare(acquire())
    raw = frame.to_csv(index=False).encode()
    key = digest(SHA.encode() + raw)
    folder = ROOT / "real" / key
    splits = {}
    meta = dict(source=SOURCE, version=key, processed=len(frame)+excluded, zero_excluded=excluded,
                records=len(frame), duplicates=0, schema=frame.dtypes.astype(str).to_dict(),
                features=FEATURES, validation="passed", splits={})
    for name, part in frame.groupby("split"):
        splits[name] = part
        content = part.to_csv(index=False).encode()
        path = folder / (name + ".csv")
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Modified split " + name)
        if not path.exists():
            atomic(path, content)
        meta["splits"][name] = dict(rows=len(part), sha256=digest(content),
                                    numeric=part.describe().to_dict(),
                                    categories={k: part[k].value_counts().to_dict() for k in ("gpu", "victim", "neighbor")})
    if not (folder / "metadata.json").exists():
        save(folder / "metadata.json", dict(meta, created=report["timestamp"]))
    report["dataset"] = meta
    return splits


def train(report, splits, stage):
    import joblib
    import torch
    from threadpoolctl import threadpool_limits

    from .evaluation import evaluate, score
    from .models import GRID, ProfileModel

    torch.set_num_threads(1)
    days = int(os.getenv("PRISM_REFRESH_DAYS", "0"))
    if days < 0:
        raise ValueError("Negative refresh interval")
    config = dict(runtime=runtime(), source=SHA, dataset=report["dataset"]["version"], code=code_hash(),
                  contract=CONTRACT, grid=GRID, days=days, period=int(time.time() // (days*86400)) if days else 0)
    key = digest(json.dumps(config, sort_keys=True).encode())
    report.update(version=key, config=config, models={})
    folder = ROOT / "models" / key
    manifest = folder / "manifest.json"
    cached = manifest.exists()
    if stage == "evaluate" and not cached:
        raise ValueError("Train the current configuration before evaluation")
    training, valid = splits["train"], splits["validation"]
    with threadpool_limits(limits=1):
        for family, params in GRID.items():
            print(f"{family} {'reuse' if cached else 'fit'}", flush=True)
            if cached:
                item = json.loads(manifest.read_text())[family]
                model = load(item["artifact"], ROOT)
            else:
                trials = []
                for param in params:
                    candidate = ProfileModel(family, param).fit(training)
                    metrics = evaluate(candidate, valid)
                    trials.append(dict(param=param, validation=metrics, score=score(metrics)))
                    if trials[-1]["score"] == min(t["score"] for t in trials):
                        model = candidate
                model.profiles = {(r.gpu, r.victim): r.solo for r in training.itertuples()}
                buf = io.BytesIO()
                joblib.dump(model, buf, compress=3)
                raw = buf.getvalue()
                atomic(folder / (family + ".joblib"), raw)
                artifact = dict(config, family=family, version=key, checksum=digest(raw), bytes=len(raw))
                item = dict(artifact=artifact, trials=trials, param=model.param)
                model = load(artifact, ROOT)
            item["validation"] = evaluate(model, valid)
            item["score"] = score(item["validation"])
            report["models"][family] = item
        if not cached:
            save(manifest, report["models"])
        report["training"] = "reused" if cached else "trained"
        if stage == "train":
            return
        baseline = float(abs(valid.slowdown - training.slowdown.median()).mean())
        eligible = []
        for family, item in report["models"].items():
            m = item["validation"]
            if m["mae"] < baseline and m["chosen"] < m["uniform"] and m["warm_ms"] < 50 and item["artifact"]["bytes"] < 64000000:
                eligible.append((item["score"], family))
        winner = min(eligible)[1] if eligible else None
        report.update(selected=winner, validation_baseline=baseline, eligible=eligible,
                      rationale="Beat train median MAE and uniform replay on validation, warm <50 ms, <64 MB. Minimize MAE + .2(worst GPU MAE + p95 error) + regret.")
        for item in report["models"].values():
            item["test"] = evaluate(load(item["artifact"], ROOT), splits["test"])
        if not winner:
            raise ValueError("No model passed validation")
        if stage == "pipeline":
            publish(report, valid, folder)


def publish(report, valid, folder):
    import tempfile

    artifact = report["models"][report["selected"]]["artifact"]
    group = next(g for _, g in valid.groupby(["gpu", "victim"]) if len(g) >= 2)
    candidates = [dict(node=str(i), eligible=True, features=row)
                  for i, row in enumerate(group[FEATURES].iloc[:2].to_dict("records"))]
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        staging = Path(tmp)
        (staging / "models").symlink_to((ROOT / "models").resolve())
        save(staging / "approved.json", artifact)
        result = rank(candidates, staging)
        if result["fallback"]:
            raise ValueError(f"Staging failed {result}")
    proc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_physical.py", "-v"],
                          capture_output=True, text=True, env=dict(os.environ, PRISM_TEST_PROFILE_VERSION=artifact["version"]))
    report["tests"] = dict(exit=proc.returncode, output=proc.stderr)
    if proc.returncode or "Ran 0 tests" in proc.stderr:
        raise RuntimeError(proc.stderr)
    save(folder / "example.json", candidates)
    save(ROOT / "approved.json", artifact)
    report["scheduler"] = result


def run(stage, input_file=None):
    start = time.monotonic()
    stamp = datetime.now(timezone.utc)  # noqa: UP017
    path = ROOT / "reports" / (stamp.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8])
    report = dict(timestamp=stamp.isoformat(), stage=stage, training="not run", tests="not run",
                  scheduler="unchanged", errors=[], warnings=[], status="failed")
    ROOT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught, (ROOT / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if stage == "inference":
                path_in = Path(input_file) if input_file else ROOT / "models" / json.loads((ROOT / "approved.json").read_text())["version"] / "example.json"
                report["scheduler"] = rank(json.loads(path_in.read_text()))
                print(report["scheduler"])
                if report["scheduler"]["fallback"]:
                    report["warnings"].append("Fallback used")
            else:
                if stage == "pipeline":
                    from .simulation import stress
                    report["simulation"] = stress()
                splits = dataset(report)
                if stage != "dataset":
                    train(report, splits, stage)
            report["status"] = "ok"
        except Exception:
            report["errors"].append(traceback.format_exc())
            raise
        finally:
            report["warnings"].extend(sorted(set(str(w.message) for w in caught)))
            report.update(seconds=time.monotonic()-start, cpu_seconds=time.process_time(),
                          peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
            save(path.with_suffix(".json"), report)
            lines = [f"# Gavel physical profiles — {stage} {report['status']}", report["timestamp"],
                     f"Training {report['training']}, selected {report.get('selected')}", report.get("rationale", ""),
                     "Held-out throughput slowdown and offline replay", *report["errors"], *report["warnings"]]
            for name, item in report.get("models", {}).items():
                if "test" in item:
                    m = item["test"]
                    lines.append(f"- {name} MAE {m['mae']:.4f}, chosen {m['chosen']:.3f}, uniform {m['uniform']:.3f}, warm {m['warm_ms']:.2f} ms")
            atomic(path.with_suffix(".md"), "\n\n".join(lines).encode())
            print(path.with_suffix(".json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dataset", "train", "evaluate", "pipeline", "inference"])
    parser.add_argument("--input")
    args = parser.parse_args()
    run(args.stage, args.input)

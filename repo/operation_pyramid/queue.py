
"""OP13 queue: freeze the cycle-3 contract and stage the arms."""
import argparse
import json

from ..op_direct.common import E, ROOT
from ..operation_baselines import queue as scheduler
from .worker import ARMS, RUN, SEEDS


DATA = ROOT / "runs" / "CYCLE3_DATA_V1"
MODULE_FILES = ("items.py", "runtime.py", "objective.py", "scoring.py", "worker.py",
                "queue.py", "local.py", "taxonomy.py", "__init__.py")
DATA_FILES = ("OPERATIONS_TRAIN.jsonl", "DEV.jsonl", "TEST.jsonl", "CHA_INCLUSION.jsonl",
              "CHA_INFER_SYM.jsonl", "CHA_INFER_NUM.jsonl", "CHA_NEST.jsonl",
              "CHA_TRANSFORM.jsonl", "SPLIT.json", "PANELS.json", "MATERIAL_STATS.json")


def jobs(stage):
    if stage == "pilot":
        return [("pilot", "PILOT_S%d_%s" % (SEEDS[0], arm), arm, SEEDS[0])
                for arm in ("plain", "experts")]
    if stage == "stageA":
        return [("stageA", "S%d_plain" % seed, "plain", seed) for seed in SEEDS]
    return [("stageB", "S%d_%s" % (seed, arm), arm, seed)
            for seed in SEEDS for arm in ("shared", "experts")]


def prepare():
    design = E.read(RUN / "DESIGN.json")
    for rel, digest in design["sources"].items():
        assert E.sha(ROOT / rel) == digest, rel
    plan = dict(
        run=RUN.name, sources=design["sources"], changes=design["changes"],
        data={name: E.sha(DATA / name) for name in DATA_FILES},
        arms=list(ARMS), seeds=list(SEEDS), batch=8, lr=3e-5, epochs=2,
        loss="L_ans + w_base[0.5 bind + 0.5 copy] + w_route[1.0 router] "
             "+ w_exp[1.0 inclusion + 1.0 infer + 0.5 nested + 0.5 transform]; "
             "w_base=w_route=0.20/0.15/0.10, w_exp=1.0/0.5/0.25 (protocol 12.9)",
        selection="VAL semantic -> class macro -> earlier step",
        scoring="semantic primary with P1 program layer; strict sensitivity",
        budget="cycle-3 cap 30; first batch = stageA 2 + stageB 4")
    E.write(RUN / "PLAN.json", plan)
    print(json.dumps(dict(run=RUN.name, data_files=len(plan["data"]), module_files=len(plan["sources"]))))


def worker(job, arm, seed):
    import subprocess
    import sys
    cmd = [sys.executable, "-u", "-m", __package__ + ".worker", arm, str(seed)]
    if job == "pilot":
        cmd.append("--pilot")
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("stage", choices=("pilot", "stageA", "stageB"))
    r.add_argument("--gpus", required=True)
    w = sub.add_parser("worker")
    w.add_argument("job")
    w.add_argument("identity")
    w.add_argument("arm", choices=ARMS)
    w.add_argument("seed", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "run":
        scheduler.RUN = RUN
        scheduler.__package__ = __package__
        scheduler.jobs = jobs
        scheduler.run(args.stage, args.gpus.split(","))
    else:
        worker(args.job, args.arm, args.seed)

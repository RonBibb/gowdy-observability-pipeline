"""Route 3.2 extension: v1's distant random starts (amplitudes 3 and 10, seeds 0-5, K = 16, n = 256) under the
single-reading configurations A (orbit + terminal gradient) and B (orbit + terminal mean), with O as the control.
Solver behaviour only: a recovered start is not a uniqueness statement, and a stall is not a second history.

usage: python -B multistart.py OUT_JSONL
"""
import json
import os
import signal
import sys
import time

import numpy as np

import stalled_replay as SR
import u1_probe as U


class TimeLimit(BaseException):
    pass


def _alarm(signum, frame):
    raise TimeLimit()


def main(out):
    c, fwd, data, Uth, state = U.context(16, 256)
    done = set()
    if os.path.exists(out):
        done = {json.dumps(json.loads(l)["job"], sort_keys=True) for l in open(out)}
    signal.signal(signal.SIGALRM, _alarm)
    with open(out, "a") as fh:
        for amp in (3.0, 10.0):
            for seed in range(6):
                for cf in ("O", "A", "B"):
                    job = {"amp": amp, "seed": seed, "config": cf}
                    if json.dumps(job, sort_keys=True) in done:
                        continue
                    f0 = U.start_vector({"start": "random", "K": 16, "amp": amp, "seed": seed}, 256, Uth, state)
                    t0 = time.time()
                    signal.alarm(150)
                    try:
                        _, r = SR.lm(f0.copy(), cf)
                    except TimeLimit:
                        r = {"status": "time_limit"}
                    finally:
                        signal.alarm(0)
                    r["wall_s"] = time.time() - t0
                    fh.write(json.dumps({"job": job, "result": r}) + "\n")
                    fh.flush()
                    print(json.dumps({"job": job, "status": r["status"],
                                      "dist": r.get("final_distance_to_truth_L2"), "wall": round(r["wall_s"], 1)}),
                          flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

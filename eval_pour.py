"""Accuracy of the closed-loop pour skill over random scenes (no LLM).
Usage: MUJOCO_GL=egl python eval_pour.py --episodes 20"""
import argparse, os, random, sys
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from pour_env import PourEnv, BINS

ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=20); a = ap.parse_args()
env = PourEnv(seed=0, log=False)
errs, spills, fails = [], [], 0
for ep in range(a.episodes):
    env.reset(ep)
    rnd = random.Random(ep)
    target, units = rnd.choice(list(BINS)), rnd.choice([10, 15, 20, 30, 40])
    r1 = env.call("pick_cup")
    r2 = env.call("pour", target=target, units=units) if r1["ok"] else r1
    if not r2["ok"]:
        fails += 1; print(ep, "FAIL", r2["error"]); continue
    errs.append(r2["poured"] - units); spills.append(r2["spilled"])
    print(ep, target, "asked", units, "poured", r2["poured"], "spilled", r2["spilled"])
e = np.abs(errs)
print(f"\nsuccess {len(errs)}/{a.episodes} | mean abs error {e.mean():.1f} units | "
      f"within 3 units {np.mean(e <= 3):.0%} | mean spill {np.mean(spills):.1f} units")

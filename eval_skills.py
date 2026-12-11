"""Measure how reliable the pick/place skills are, with no LLM involved.
Usage: python eval_skills.py --episodes 50"""
import argparse, itertools, random
from robot_env import ArmEnv, CUBES, PLATES

ap = argparse.ArgumentParser(); ap.add_argument("--episodes", type=int, default=50); a = ap.parse_args()
env = ArmEnv(seed=0, log=False)
ok = 0; fails = []
for ep in range(a.episodes):
    env.reset(ep)
    rnd = random.Random(ep)
    cube, plate = rnd.choice(list(CUBES)), rnd.choice(list(PLATES))
    r1 = env.call("pick", obj=cube)
    r2 = env.call("place", target=plate) if r1["ok"] else r1
    if r1["ok"] and r2["ok"]:
        ok += 1
    else:
        fails.append((ep, cube, plate, (r2 if r1["ok"] else r1)["error"]))
print(f"pick+place success: {ok}/{a.episodes} = {ok / a.episodes:.0%}")
for f in fails[:10]:
    print("  fail:", f)

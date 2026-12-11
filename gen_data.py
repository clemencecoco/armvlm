"""Generate a vision-language SFT dataset: (camera image, instruction) -> JSON tool plan.

Output follows LLaMA-Factory's multimodal ShareGPT format:
  data/images/*.png, data/train.json, data/test.json, data/dataset_info.json
Train and test use different scenes (different seeds), so test scenes are never seen in training.

Usage: MUJOCO_GL=egl python gen_data.py --scenes 1500 --per-scene 3
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
from PIL import Image

from robot_env import ArmEnv, CUBES, PLATES
from tasks import make_task, make_pour_task

POUR_SYSTEM = (
    "You plan actions for a robot arm that pours liquid. Look at the image and the instruction. "
    "A full cup holds 80 units; the current amount is given. Containers: red_bin, green_bin, blue_bin. "
    "Left/right are as seen in the image. Answer with JSON only: "
    '{"plan": [{"tool": "pick_cup"}, {"tool": "pour", "target": ..., "units": ...}, ...], "reply": "..."}. '
    "If the instruction cannot be done, return an empty plan and explain in reply."
)

SYSTEM = (
    "You plan actions for a robot arm. Look at the image and the instruction. "
    f"Cubes: {', '.join(CUBES)}. Plates: {', '.join(PLATES)}. "
    "Left/right are as seen in the image. Answer with JSON only: "
    '{"plan": [{"tool": "pick", "obj": ...}, {"tool": "place", "target": ...}, ...], "reply": "..."}. '
    "If the instruction cannot be done, return an empty plan and explain in reply."
)

ap = argparse.ArgumentParser()
ap.add_argument("--scenes", type=int, default=1500)
ap.add_argument("--per-scene", type=int, default=3)
ap.add_argument("--test-frac", type=float, default=0.1)
ap.add_argument("--out", default="data")
ap.add_argument("--scene", choices=["cubes", "pour"], default="cubes")
a = ap.parse_args()

out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
if a.scene == "pour":
    from pour_env import PourEnv
    env, task_fn, system = PourEnv(seed=0, log=False), make_pour_task, POUR_SYSTEM
else:
    env, task_fn, system = ArmEnv(seed=0, log=False), make_task, SYSTEM
train, test = [], []
n_test_scenes = int(a.scenes * a.test_frac)
for seed in range(a.scenes):
    state = env.reset(seed)
    img = f"images/scene_{seed:05d}.png"
    Image.fromarray(env.render("overview")).save(out / img)
    rng = random.Random(seed)
    seen = set()
    for _ in range(a.per_scene * 4):
        t = task_fn(state, rng)
        if t is None or t[0] in seen:
            continue
        seen.add(t[0])
        ins, target, goal = t
        if a.scene == "pour":
            ins = f"(Cup holds {state['cup']['liquid_units']} units.) " + ins
        ex = {"messages": [{"role": "system", "content": system},
                           {"role": "user", "content": "<image>" + ins},
                           {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}],
              "images": [img], "seed": seed, "goal": goal}
        (test if seed < n_test_scenes else train).append(ex)
        if len(seen) >= a.per_scene:
            break
    if seed % 100 == 0:
        print(f"scene {seed}/{a.scenes}: {len(train)} train, {len(test)} test", flush=True)

for name, rows in [("train", train), ("test", test)]:
    (out / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
info = {f"{'pour' if a.scene == 'pour' else 'arm'}_{n}": {"file_name": f"{n}.json", "formatting": "sharegpt",
                     "columns": {"messages": "messages", "images": "images"},
                     "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                              "assistant_tag": "assistant", "system_tag": "system"}} for n in ("train", "test")}
(out / "dataset_info.json").write_text(json.dumps(info, indent=1))
print(f"done: {len(train)} train, {len(test)} test examples in {out}/")

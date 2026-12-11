"""Score model plans on the test set, including actually running them in the simulator.

  python eval_plans.py --data data --pred preds.jsonl     # score a model's predictions
  python eval_plans.py --data data --baseline text        # text-only baseline (no image)

preds.jsonl: one line per test example, in order: {"prediction": "<raw model output>"}
Metrics:
  json_valid  output parses as the expected JSON
  plan_exact  plan matches the ground truth exactly
  sim_success the plan, executed in MuJoCo, leaves every cube on its goal plate
              (for impossible instructions: the model returns an empty plan)
"""
import argparse, json, os, re, sys
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
from robot_env import ArmEnv

COLORS = {"red": "red_cube", "红": "red_cube", "green": "green_cube", "绿": "green_cube",
          "blue": "blue_cube", "蓝": "blue_cube"}
PLATE = {"yellow": "yellow_plate", "黄": "yellow_plate", "purple": "purple_plate", "紫": "purple_plate"}


BIN = {"red": "red_bin", "红": "red_bin", "green": "green_bin", "绿": "green_bin", "blue": "blue_bin", "蓝": "blue_bin"}


def text_baseline_pour(instruction: str) -> str:
    """Words only: reads colors and digits, guesses 20 units for fractions and red_bin for positions."""
    body = instruction.split(")", 1)[-1]
    nums = [int(x) for x in re.findall(r"\d+", body)]
    u = nums[0] if nums else 20
    bins = [v for k, v in BIN.items() if k in body]
    if not bins:
        bins = ["red_bin"]
    plan = [{"tool": "pick_cup"}] + [{"tool": "pour", "target": b, "units": u} for b in dict.fromkeys(bins)]
    return json.dumps({"plan": plan})


def text_baseline(instruction: str) -> str:
    """Guesses from words alone. Gets color-named tasks right and must guess on spatial ones."""
    cube = next((v for k, v in COLORS.items() if k in instruction), "red_cube")
    plate = [v for k, v in PLATE.items() if k in instruction]
    plate = plate[-1] if plate else "yellow_plate"
    if any(w in instruction for w in ("orange", "white", "black", "橙", "白", "黑")):
        return json.dumps({"plan": [], "reply": "not found"})
    if "all" in instruction or "所有" in instruction:
        return json.dumps({"plan": [s for c in ("red_cube", "green_cube", "blue_cube")
                                    for s in ({"tool": "pick", "obj": c}, {"tool": "place", "target": plate})]})
    return json.dumps({"plan": [{"tool": "pick", "obj": cube}, {"tool": "place", "target": plate}]})


def parse(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
        return out if isinstance(out.get("plan"), list) else None
    except (json.JSONDecodeError, AttributeError):
        return None


def run_pour_in_sim(env, seed: int, plan: list, goal: dict) -> bool:
    """Success = every goal container received its amount within max(3 units, 15%)."""
    env.reset(seed)
    got = {}
    for step in plan[:6]:
        tool = step.get("tool")
        if tool == "pick_cup":
            env.call("pick_cup")
        elif tool == "pour":
            r = env.call("pour", target=step.get("target"), units=int(step.get("units", 0)))
            if r.get("ok"):
                got[step["target"]] = got.get(step["target"], 0) + r["poured"]
        else:
            return False
    if not goal:
        return len(plan) == 0
    return all(abs(got.get(b, 0) - u) <= max(3, 0.15 * u) for b, u in goal.items())


def run_in_sim(env: ArmEnv, seed: int, plan: list, goal: dict) -> bool:
    env.reset(seed)
    for step in plan[:12]:
        tool = step.get("tool")
        args = {k: v for k, v in step.items() if k != "tool"}
        if tool not in ("pick", "place"):
            return False
        env.call(tool, **args)
    if not goal:
        return len(plan) == 0
    s = env.state()["objects"]
    return all(s[c]["on"] == p for c, p in goal.items())


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--pred")
ap.add_argument("--baseline", choices=["text"])
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--no-sim", action="store_true", help="skip executing plans (pouring is slow)")
a = ap.parse_args()

test = json.load(open(os.path.join(a.data, "test.json")))
if a.limit:
    test = test[:a.limit]
if a.pred:
    preds = [json.loads(l)["prediction"] for l in open(a.pred)]
else:
    pour_data = '"pick_cup"' in test[0]["messages"][2]["content"] or "pour" in test[0]["messages"][0]["content"]
    fn = text_baseline_pour if pour_data else text_baseline
    preds = [fn(ex["messages"][1]["content"]) for ex in test]

pour = '"pick_cup"' in test[0]["messages"][2]["content"] or "pour" in test[0]["messages"][0]["content"]
if pour:
    from pour_env import PourEnv
    env = None if a.no_sim else PourEnv(seed=0, log=False)
else:
    env = None if a.no_sim else ArmEnv(seed=0, log=False)
n = len(test); valid = exact = success = 0
for ex, raw in zip(test, preds):
    gt = json.loads(ex["messages"][2]["content"])
    out = parse(raw)
    if out is None:
        continue
    valid += 1
    exact += out["plan"] == gt["plan"]
    if env is not None:
        success += (run_pour_in_sim if pour else run_in_sim)(env, ex["seed"], out["plan"], ex["goal"])
msg = f"examples {n} | json_valid {valid/n:.1%} | plan_exact {exact/n:.1%}"
print(msg + ("" if env is None else f" | sim_success {success/n:.1%}"))

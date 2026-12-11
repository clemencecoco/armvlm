"""Portfolio video: instruction -> model plan -> robot executing it, with the camera image the model saw.

  python make_demo.py --data data --pred preds_lora.jsonl --out demo_vlm.mp4
  python make_demo.py --data data --pred preds_lora.jsonl --idx 3 17 42   # pick examples yourself

By default it picks a varied set where the fine-tuned model succeeded and the text-only baseline
(which never sees the image) gets the plan wrong. Every plan shown is the model's real output.
"""
import argparse, glob, json, os, sys
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robot_env import ArmEnv
import re

# helpers copied from eval_plans.py (that file runs on import)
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



E = sys.modules[__name__]

W, H = 1280, 720
BG, PANEL, INK, MUTED = (18, 20, 26), (30, 33, 42), (235, 237, 242), (150, 156, 170)
GOOD, BAD, HI = (88, 200, 120), (235, 95, 95), (255, 196, 64)


def font(size, mono=False, bold=False):
    pats = (["DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"] if mono else []) + \
           ["NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc", "NotoSansCJK*",
            "wqy-*.ttc", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for p in pats:
        for root in ("/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts")):
            hits = glob.glob(f"{root}/**/{p}", recursive=True)
            if hits:
                return ImageFont.truetype(hits[0], size)
    return ImageFont.load_default()


F_TITLE, F_BODY, F_SMALL = font(30, bold=True), font(24), font(18)
F_MONO, F_MONO_B = font(19, mono=True), font(19, mono=True, bold=True)
F_SYM = ImageFont.truetype(glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True)[0], 20) \
    if glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True) else F_SMALL
HAS_CJK = "CJK" in getattr(F_BODY, "path", "") or "wqy" in getattr(F_BODY, "path", "")


def wrap(draw, text, f, width):
    lines, cur = [], ""
    for ch in text:   # char-level wrap works for both English (mostly) and Chinese
        if draw.textlength(cur + ch, font=f) > width and ch not in "，。、！？”\"'.,!?":
            cut = cur.rfind(" ")
            if cut > 0 and ch != " ":
                lines.append(cur[:cut]); cur = cur[cut + 1:] + ch
            else:
                lines.append(cur); cur = ch.lstrip()
        else:
            cur += ch
    return lines + [cur]


def step_str(s):
    args = ", ".join(f'{v}' for k, v in s.items() if k != "tool")
    return f"{s.get('tool')}({args})"


def frame(scene_img, instruction, plan, reply, active, sim, verdict=None, baseline=None, idx=0, total=1):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((32, 20), "Language → fine-tuned VLM → MCP tools → robot", font=F_TITLE, fill=INK)
    d.text((W - 32, 28), f"Qwen2-VL-2B + LoRA  ·  held-out scene  ·  {idx}/{total}", font=F_SMALL, fill=MUTED, anchor="ra")

    # left column: what the model sees + what it says
    x0, y = 32, 76
    d.rounded_rectangle((x0 - 12, y - 10, 540, H - 24), 14, fill=PANEL)
    d.text((x0, y), "MODEL INPUT", font=F_SMALL, fill=MUTED); y += 28
    thumb = Image.fromarray(scene_img).resize((240, 180))
    im.paste(thumb, (x0, y))
    tx = x0 + 256
    for ln in wrap(d, f"“{instruction}”", F_BODY, 520 - tx)[:6]:
        d.text((tx, y), ln, font=F_BODY, fill=INK); y_end = y; y += 32
    y = max(y, 76 + 28 + 180) + 18
    d.text((x0, y), "MODEL OUTPUT → MCP TOOL CALLS", font=F_SMALL, fill=MUTED); y += 30
    if not plan:
        d.text((x0, y), "plan: []   (nothing to execute)", font=F_MONO_B, fill=HI); y += 30
        for ln in wrap(d, f"reply: {reply}", F_BODY, 480)[:3]:
            d.text((x0, y), ln, font=F_BODY, fill=INK); y += 32
    for i, s in enumerate(plan[:8]):
        on = i == active
        col = HI if on else (INK if active is None or i > active else MUTED)
        d.text((x0, y), ("▶ " if on else "  ") + f"{i + 1}. {step_str(s)}", font=F_MONO_B if on else F_MONO, fill=col)
        y += 28
    if baseline is not None:
        y = H - 120
        d.text((x0, y), "Text-only baseline (no image) would do:", font=F_SMALL, fill=MUTED); y += 26
        bl = "  ".join(step_str(s) for s in baseline[:2]) or "[]"
        d.text((x0, y), bl[:46], font=F_MONO, fill=BAD); y += 26
        d.text((x0, y), "✗", font=F_SYM, fill=BAD); d.text((x0 + 22, y), "wrong plan", font=F_SMALL, fill=BAD)

    # right: simulator
    sx, sy = 564, 76
    d.text((sx, sy), "MUJOCO SIMULATION (Franka Panda)", font=F_SMALL, fill=MUTED)
    im.paste(Image.fromarray(sim).resize((684, 513)), (sx, sy + 28))
    if verdict is not None:
        ok = verdict
        label = ("correctly refused" if not plan else "task completed") if ok else "task failed"
        d.rounded_rectangle((sx + 20, sy + 48, sx + 320, sy + 100), 12, fill=GOOD if ok else BAD)
        d.text((sx + 44, sy + 74), "✓" if ok else "✗", font=font(28), fill=(10, 10, 10), anchor="lm")
        d.text((sx + 76, sy + 74), label, font=F_BODY, fill=(10, 10, 10), anchor="lm")
    return np.asarray(im)


def run_clip(env, ex, out, idx, total, show_baseline):
    instruction = ex["messages"][1]["content"].replace("<image>", "").strip()
    pred = E.parse(ex["pred"]) or {"plan": [], "reply": "(unparseable)"}
    plan, reply = pred["plan"], pred.get("reply", "")
    env.reset(ex["seed"])
    scene = env.render("overview")
    baseline = None
    if show_baseline:
        b = E.parse(E.text_baseline(ex["messages"][1]["content"]))
        if b and b["plan"] != json.loads(ex["messages"][2]["content"])["plan"]:
            baseline = b["plan"]
    hold = lambda n, **kw: [out.append_data(frame(scene, instruction, plan, reply, sim=scene, idx=idx, total=total,
                                                  baseline=baseline, **kw)) for _ in range(n)]
    hold(38, active=None)
    env.record, env.frames = True, []
    for i, s in enumerate(plan[:12]):
        start = len(env.frames)
        env.call(s.get("tool"), **{k: v for k, v in s.items() if k != "tool"})
        for f in env.frames[start::2]:     # 2x speed
            out.append_data(frame(scene, instruction, plan, reply, active=i, sim=f, idx=idx, total=total, baseline=baseline))
        env.frames.clear()   # keep memory flat
    env.record = False
    st = env.state()["objects"]
    ok = (len(plan) == 0) if not ex["goal"] else all(st[c]["on"] == p for c, p in ex["goal"].items())
    last = env.render("overview")
    for _ in range(50):
        out.append_data(frame(scene, instruction, plan, reply, active=None, sim=last, verdict=ok, idx=idx, total=total, baseline=baseline))
    return ok


def kind_of(ex):
    t = ex["messages"][1]["content"]
    gt = json.loads(ex["messages"][2]["content"])
    zh = any("一" <= c <= "鿿" for c in t)
    if not gt["plan"]: k = "missing"
    elif len(gt["plan"]) > 2: k = "all"
    elif any(w in t for w in ("left", "right", "closest", "farthest", "左", "右", "最近", "最远")): k = "spatial"
    else: k = "other"
    return k, zh


def choose(test, n):
    want = [("spatial", False), ("spatial", True), ("all", False), ("missing", True), ("spatial", False), ("all", True)]
    picked = []
    for k, zh in want:
        for i, ex in enumerate(test):
            if i in picked or (zh and not HAS_CJK):
                continue
            if kind_of(ex) != (k, zh):
                continue
            pred = E.parse(ex["pred"])
            gt = json.loads(ex["messages"][2]["content"])
            if not pred or pred["plan"] != gt["plan"]:
                continue
            picked.append(i); break
        if len(picked) >= n:
            break
    return picked


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="demo_vlm.mp4")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--idx", type=int, nargs="*")
    a = ap.parse_args()
    test = json.load(open(os.path.join(a.data, "test.json")))
    for ex, line in zip(test, open(a.pred)):
        ex["pred"] = json.loads(line)["prediction"]
    test = [ex for ex in test if "pred" in ex]
    idx = a.idx or choose(test, a.n)
    print("examples:", idx, "(CJK font found)" if HAS_CJK else "(no CJK font: English examples only)")
    env = ArmEnv(seed=0, log=False)
    with imageio.get_writer(a.out, fps=25, codec="libx264", quality=8, macro_block_size=1) as out:
        for k, i in enumerate(idx, 1):
            ok = run_clip(env, test[i], out, k, len(idx), show_baseline=True)
            print(f"  #{i} {kind_of(test[i])} -> {'success' if ok else 'FAILED'}")
    print("wrote", a.out)

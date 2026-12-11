"""Instruction templates with ground-truth plans computed from the simulator.

Many instructions refer to objects by position ("the leftmost cube", "the cube closest to
the robot"), so a model has to look at the image to answer. "Left/right" is as seen in the
overview camera image: image right = +y in the robot frame.
"""
from __future__ import annotations

import random

import numpy as np

from robot_env import CUBES, PLATES

COLOR = {"red_cube": ("red", "红色"), "green_cube": ("green", "绿色"), "blue_cube": ("blue", "蓝色"),
         "yellow_plate": ("yellow", "黄色"), "purple_plate": ("purple", "紫色")}
MIN_GAP = 0.06  # skip spatial questions when the answer would be ambiguous


def _pp(obj, plate):
    return [{"tool": "pick", "obj": obj}, {"tool": "place", "target": plate}]


def make_task(state: dict, rng: random.Random):
    """Return (instruction, target_json, goal) or None if this scene doesn't support the sampled task.
    goal maps cube -> plate that must hold after execution (empty for a refusal)."""
    cubes = {k: np.array(v["position"]) for k, v in state["objects"].items()}
    plates = {k: np.array(v["position"]) for k, v in state["plates"].items()}
    zh = rng.random() < 0.5
    kind = rng.choice(["color", "color", "spatial_cube", "spatial_plate", "relational", "all", "missing"])

    def ordered(d, key):
        items = sorted(d, key=key)
        gaps = [abs(key(items[i + 1]) - key(items[i])) for i in range(len(items) - 1)]
        return items, min(gaps)

    if kind == "color":
        c, p = rng.choice(list(CUBES)), rng.choice(list(PLATES))
        ins = f"把{COLOR[c][1]}方块放到{COLOR[p][1]}盘子上。" if zh else f"Put the {COLOR[c][0]} cube on the {COLOR[p][0]} plate."
        return ins, {"plan": _pp(c, p), "reply": "OK."}, {c: p}

    if kind == "spatial_cube":
        mode = rng.choice(["left", "right", "near", "far"])
        key = {"left": lambda n: cubes[n][1], "right": lambda n: -cubes[n][1],
               "near": lambda n: cubes[n][0], "far": lambda n: -cubes[n][0]}[mode]
        items, gap = ordered(list(cubes), key)
        if gap < MIN_GAP:
            return None
        c, p = items[0], rng.choice(list(PLATES))
        en = {"left": "leftmost cube", "right": "rightmost cube", "near": "cube closest to the robot",
              "far": "cube farthest from the robot"}[mode]
        cn = {"left": "最左边的方块", "right": "最右边的方块", "near": "离机器人最近的方块", "far": "离机器人最远的方块"}[mode]
        ins = f"把{cn}放到{COLOR[p][1]}盘子上。" if zh else f"Put the {en} on the {COLOR[p][0]} plate."
        return ins, {"plan": _pp(c, p), "reply": "OK."}, {c: p}

    if kind == "spatial_plate":
        (left, right), gap = ordered(list(plates), lambda n: plates[n][1])
        if gap < MIN_GAP:
            return None
        side = rng.choice(["left", "right"])
        p = left if side == "left" else right
        c = rng.choice(list(CUBES))
        cn = "左边" if side == "left" else "右边"
        ins = f"把{COLOR[c][1]}方块放到{cn}的盘子上。" if zh else f"Put the {COLOR[c][0]} cube on the plate on the {side}."
        return ins, {"plan": _pp(c, p), "reply": "OK."}, {c: p}

    if kind == "relational":
        p_ref = rng.choice(list(PLATES))
        d = sorted(cubes, key=lambda n: np.linalg.norm(cubes[n][:2] - plates[p_ref][:2]))
        dist = [np.linalg.norm(cubes[n][:2] - plates[p_ref][:2]) for n in d]
        if dist[1] - dist[0] < MIN_GAP:
            return None
        other = [p for p in PLATES if p != p_ref][0]
        c = d[0]
        ins = (f"把离{COLOR[p_ref][1]}盘子最近的方块放到{COLOR[other][1]}盘子上。" if zh else
               f"Move the cube closest to the {COLOR[p_ref][0]} plate onto the {COLOR[other][0]} plate.")
        return ins, {"plan": _pp(c, other), "reply": "OK."}, {c: other}

    if kind == "all":
        p = rng.choice(list(PLATES))
        order = sorted(cubes, key=lambda n: np.linalg.norm(cubes[n][:2] - plates[p][:2]))
        plan = [step for c in order for step in _pp(c, p)]
        ins = f"把所有方块都放到{COLOR[p][1]}盘子上。" if zh else f"Put all the cubes on the {COLOR[p][0]} plate."
        return ins, {"plan": plan, "reply": "OK."}, {c: p for c in order}

    # missing object: the right answer is to do nothing and say why
    color_en, color_zh = rng.choice([("orange", "橙色"), ("white", "白色"), ("black", "黑色")])
    ins = f"把{color_zh}方块拿起来。" if zh else f"Pick up the {color_en} cube."
    reply = f"场景里没有{color_zh}方块。" if zh else f"There is no {color_en} cube in the scene."
    return ins, {"plan": [], "reply": reply}, {}


# ---------------------------------------------------------------- pouring scene
BIN_COLOR = {"red_bin": ("red", "红色"), "green_bin": ("green", "绿色"), "blue_bin": ("blue", "蓝色")}
AMOUNTS = [("a quarter of the cup", "四分之一杯", 0.25), ("half the cup", "半杯", 0.5),
           ("three quarters of the cup", "四分之三杯", 0.75)]


def make_pour_task(state: dict, rng: random.Random):
    """Pour tasks. Amounts come as units ("20 units") or fractions ("half the cup") that the model
    must convert using the cup level; containers by color or by position in the image."""
    bins = {k: np.array(v["position"]) for k, v in state["containers"].items()}
    full = state["cup"]["capacity_units"]
    have = state["cup"]["liquid_units"]
    zh = rng.random() < 0.5
    kind = rng.choice(["color_units", "color_fraction", "spatial", "two_containers", "too_much"])

    def amount():
        if rng.random() < 0.5:
            u = rng.choice([10, 15, 20, 25, 30])
            return u, f"{u} units", f"{u} 份"
        en, cn, f = rng.choice(AMOUNTS)
        return int(round(f * full)), en, cn

    def ref_color(b):
        return f"the {BIN_COLOR[b][0]} container", f"{BIN_COLOR[b][1]}容器"

    if kind in ("color_units", "color_fraction"):
        b = rng.choice(list(bins))
        if kind == "color_units":
            u = rng.choice([10, 15, 20, 25, 30]); en_a, cn_a = f"{u} units", f"{u} 份"
        else:
            en_a, cn_a, f = rng.choice(AMOUNTS); u = int(round(f * full))
        en_b, cn_b = ref_color(b)
        ins = f"往{cn_b}倒{cn_a}。" if zh else f"Pour {en_a} into {en_b}."
        return ins, {"plan": [{"tool": "pick_cup"}, {"tool": "pour", "target": b, "units": u}], "reply": "OK."}, {b: u}

    if kind == "spatial":
        mode = rng.choice(["left", "right", "near", "far"])
        key = {"left": lambda n: bins[n][1], "right": lambda n: -bins[n][1],
               "near": lambda n: bins[n][0], "far": lambda n: -bins[n][0]}[mode]
        items = sorted(bins, key=key)
        if abs(key(items[1]) - key(items[0])) < MIN_GAP:
            return None
        b = items[0]
        u, en_a, cn_a = amount()
        en = {"left": "the leftmost container", "right": "the rightmost container",
              "near": "the container closest to the robot", "far": "the container farthest from the robot"}[mode]
        cn = {"left": "最左边的容器", "right": "最右边的容器", "near": "离机器人最近的容器", "far": "离机器人最远的容器"}[mode]
        ins = f"往{cn}倒{cn_a}。" if zh else f"Pour {en_a} into {en}."
        return ins, {"plan": [{"tool": "pick_cup"}, {"tool": "pour", "target": b, "units": u}], "reply": "OK."}, {b: u}

    if kind == "two_containers":
        b1, b2 = rng.sample(list(bins), 2)
        u = rng.choice([10, 15, 20])
        (e1, c1), (e2, c2) = ref_color(b1), ref_color(b2)
        ins = (f"往{c1}和{c2}各倒{u} 份。" if zh else f"Pour {u} units into {e1} and {u} units into {e2}.")
        plan = [{"tool": "pick_cup"}, {"tool": "pour", "target": b1, "units": u}, {"tool": "pour", "target": b2, "units": u}]
        return ins, {"plan": plan, "reply": "OK."}, {b1: u, b2: u}

    # asks for more than the cup holds: refuse and explain
    b = rng.choice(list(bins))
    u = have + rng.choice([10, 20, 40])
    en_b, cn_b = ref_color(b)
    ins = f"往{cn_b}倒{u} 份。" if zh else f"Pour {u} units into {en_b}."
    reply = (f"杯子里只有 {have} 份，无法倒 {u} 份。" if zh else f"The cup only holds {have} units, so I can't pour {u}.")
    return ins, {"plan": [], "reply": reply}, {}

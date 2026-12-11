"""Pouring scene: the Panda grasps a cup of "liquid" (small spheres) and pours a requested
amount into one of several small containers, stopping by measuring what has landed.

MuJoCo has no fluid solver, so liquid is approximated by rigid spheres (a common stand-in).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from robot_env import ArmEnv, ToolError, WORKSPACE, GRIPPER_OPEN

N_BALLS = 80
BALL_R = 0.0045
CUP_R_IN, CUP_WALL, CUP_H = 0.024, 0.003, 0.06     # inner radius, wall thickness, height (m)
BIN_IN, BIN_WALL, BIN_H = 0.045, 0.003, 0.045       # half inner width, wall thickness, height
BINS = {"red_bin": (0.85, 0.2, 0.2), "green_bin": (0.2, 0.7, 0.25), "blue_bin": (0.2, 0.35, 0.85)}
POUR_Z = 0.16           # TCP height while pouring
POUR_OFFSET = 0.04    # TCP sits this far toward the robot (-x) from the container center while pouring
POUR_DIR = -1         # tilt sign: the cup tips away from the robot, past the side without a finger
MAX_TILT = np.deg2rad(125)


def _cup_xml() -> str:
    walls = []
    n = 18
    r_mid = CUP_R_IN + CUP_WALL / 2
    half_w = np.pi * r_mid / n * 1.15
    for i in range(n):
        a = 2 * np.pi * i / n
        x, y = r_mid * np.cos(a), r_mid * np.sin(a)
        q = (np.cos(a / 2), 0, 0, np.sin(a / 2))
        walls.append(f'<geom type="box" size="{CUP_WALL/2} {half_w:.4f} {CUP_H/2}" pos="{x:.4f} {y:.4f} {CUP_H/2}" '
                     f'quat="{q[0]:.5f} 0 0 {q[3]:.5f}" class="cupwall"/>')
    return f'''
    <body name="cup" pos="0.5 0 0">
      <freejoint name="cup_joint"/>
      <geom type="cylinder" size="{CUP_R_IN + CUP_WALL} 0.002" pos="0 0 0.002" class="cupwall" mass="0.01"/>
      {"".join(walls)}
    </body>'''


def _bin_xml(name: str, rgb) -> str:
    r, g, b = rgb
    w, t, h = BIN_IN, BIN_WALL, BIN_H
    walls = [(0, w + t / 2, w + t, t / 2), (0, -(w + t / 2), w + t, t / 2),
             (w + t / 2, 0, t / 2, w + t), (-(w + t / 2), 0, t / 2, w + t)]
    geoms = "".join(f'<geom type="box" size="{sx} {sy} {h/2}" pos="{x} {y} {h/2}" rgba="{r} {g} {b} 1"/>'
                    for x, y, sx, sy in walls)
    return f'''
    <body name="{name}" mocap="true" pos="0.5 0 0">
      <geom type="box" size="{w + t} {w + t} 0.002" pos="0 0 0.002" rgba="{r} {g} {b} 1"/>
      {geoms}
    </body>'''


def _balls_xml() -> str:
    out = []
    for i in range(N_BALLS):
        out.append(f'<body name="ball{i}" pos="0 0 -1"><freejoint/>'
                   f'<geom type="sphere" size="{BALL_R}" class="liquid"/></body>')
    return "".join(out)


class PourEnv(ArmEnv):
    SCENE_NAME = "pour_scene"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _set_grip_weld(self, on: bool):
        """Grasp stabilizer. The fingers really close on the cup and the lift is checked physically;
        after that a weld holds the grasp so a full cup doesn't slowly slide in the fingers while
        tilted past 90 degrees, which two point contacts can't resist well in MuJoCo."""
        m, d = self.model, self.data
        eid = m.equality("grip").id
        if on:
            h, c = d.body("hand"), d.body("cup")
            m.eq_data[eid, 3:6] = h.xmat.reshape(3, 3).T @ (c.xpos - h.xpos)
            qh, qinv, rel = np.zeros(4), np.zeros(4), np.zeros(4)
            mujoco.mju_mat2Quat(qh, h.xmat); mujoco.mju_negQuat(qinv, qh); mujoco.mju_mulQuat(rel, qinv, c.xquat)
            m.eq_data[eid, 6:10] = rel
        d.eq_active[eid] = 1 if on else 0

    def _stiffen_gripper(self):
        # Menagerie's finger actuator squeezes with only a few newtons at cup width. Scale gain and
        # stiffness together (same open/closed positions, ~10x force, still under its 100 N limit;
        # the real Panda hand is rated 70 N) so a full cup doesn't slip while tilted.
        a = self.model.actuator("actuator8").id
        self.model.actuator_gainprm[a, 0] *= 10
        self.model.actuator_biasprm[a, 1:3] *= 10

    def _build_xml(self, panda_file: Path) -> str:
        return f'''
<mujoco model="pour">
  <include file="{panda_file.name}"/>
  <option timestep="0.001" integrator="implicitfast"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <default>
    <default class="cupwall"><geom rgba="0.9 0.9 0.95 0.55" friction="2 0.05 0.01" condim="6" mass="0.002"/></default>
    <default class="liquid"><geom rgba="0.2 0.55 1 1" mass="0.0004" friction="0.3 0.001 0.0001" condim="3"
                                  solref="0.01 1.5" priority="1"/></default>
  </default>
  <asset>
    <texture type="2d" name="grid" builtin="checker" rgb1="0.82 0.82 0.82" rgb2="0.74 0.74 0.74" width="300" height="300"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0.5 0 1.5" dir="0 0 -1" directional="true" castshadow="false"/>
    <geom name="floor" type="plane" size="2 2 0.05" material="floor"/>
    <camera name="overview" pos="1.05 0 0.65" xyaxes="0 1 0 -0.753 0 0.658" fovy="40"/>
    {_cup_xml()}
    {"".join(_bin_xml(n, c) for n, c in BINS.items())}
    {_balls_xml()}
  </worldbody>
  <equality>
    <weld name="grip" body1="hand" body2="cup" active="false" solref="0.01 1"/>
  </equality>
</mujoco>'''

    # -------------------------------------------------------------- setup
    def reset(self, seed: int | None = None) -> dict:
        if not getattr(self, "_stiffened", False):
            self._stiffen_gripper(); self._stiffened = True
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.eq_active[self.model.equality("grip").id] = 0
        self.data.qpos[self.qadr] = self.HOME_Q
        self.data.ctrl[:7] = self.HOME_Q
        self.data.ctrl[7] = GRIPPER_OPEN
        for f in ("finger_joint1", "finger_joint2"):
            self.data.qpos[self.model.joint(f).qposadr[0]] = 0.04
        placed = []
        def sample(gap, xr=(0.38, 0.62), yr=(-0.3, 0.3)):
            for _ in range(500):
                p = np.array([rng.uniform(*xr), rng.uniform(*yr)])
                if all(np.linalg.norm(p - q) > gap for q in placed):
                    placed.append(p); return p
            raise RuntimeError("could not place objects")
        cup_xy = sample(0.2)
        for name in BINS:
            xy = sample(0.17)
            self.data.mocap_pos[self.model.body(name).mocapid[0]] = [xy[0], xy[1], 0]
        adr = self.model.joint("cup_joint").qposadr[0]
        self.data.qpos[adr:adr + 7] = [cup_xy[0], cup_xy[1], 0, 1, 0, 0, 0]
        # Stack balls inside the cup in layers.
        k, z = 0, 0.004 + BALL_R
        while k < N_BALLS:
            for rr, cnt in [(0.0, 1), (0.0095, 6), (0.0185, 12)]:
                for j in range(cnt):
                    if k >= N_BALLS: break
                    a = 2 * np.pi * j / cnt + z * 40
                    jid = self.model.body(f"ball{k}").jntadr[0]
                    qa = self.model.jnt_qposadr[jid]
                    self.data.qpos[qa:qa + 7] = [cup_xy[0] + rr * np.cos(a), cup_xy[1] + rr * np.sin(a), z, 1, 0, 0, 0]
                    k += 1
            z += 2 * BALL_R + 0.0005
        self.held = None
        mujoco.mj_forward(self.model, self.data)
        rec, self.record = self.record, False
        self._settle(800)
        self.record = rec
        self.frames = []
        self._log("reset", {"seed": seed}, {"ok": True})
        return self.state()

    # -------------------------------------------------------------- state
    def _ball_pos(self) -> np.ndarray:
        return np.array([self.data.body(f"ball{i}").xpos for i in range(N_BALLS)])

    def counts(self) -> dict:
        P = self._ball_pos()
        cup = self.data.body("cup")
        local = (P - cup.xpos) @ cup.xmat.reshape(3, 3)   # ball positions in cup frame
        in_cup = (np.linalg.norm(local[:, :2], axis=1) < CUP_R_IN + 0.002) & (local[:, 2] > -0.01) & (local[:, 2] < CUP_H + 0.01)
        out = {"in_cup": int(in_cup.sum())}
        used = in_cup.copy()
        for n in BINS:
            c = self.data.body(n).xpos
            m = (np.abs(P[:, 0] - c[0]) < BIN_IN + 0.002) & (np.abs(P[:, 1] - c[1]) < BIN_IN + 0.002) & (P[:, 2] < BIN_H + 0.01) & ~used
            out[n] = int(m.sum()); used |= m
        out["spilled"] = int(((P[:, 2] < 0.02) & ~used).sum())
        return out

    def state(self) -> dict:
        r3 = lambda v: [round(float(x), 3) for x in v]
        c = self.counts()
        return {"cup": {"position": r3(self.data.body("cup").xpos), "held": self.held == "cup",
                        "liquid_units": c["in_cup"], "capacity_units": N_BALLS},
                "containers": {n: {"position": r3(self.data.body(n).xpos), "liquid_units": c[n]} for n in BINS},
                "spilled_units": c["spilled"],
                "gripper": {"position": r3(self.data.site(self.tcp).xpos), "holding": self.held,
                            "opening_m": round(float(self.data.qpos[self.model.joint("finger_joint1").qposadr[0]] * 2), 3)},
                "workspace": WORKSPACE}

    # -------------------------------------------------------------- skills
    def pick_cup(self) -> dict:
        if self.held:
            raise ToolError("Already holding the cup.", hint="Call pour(...) or put_down_cup() next.")
        p = self.data.body("cup").xpos.copy()
        self._cup_home = p.copy()
        grasp_z = CUP_H * 0.55
        self.set_gripper(True)
        self.move_to(p[0], p[1], 0.22)
        self.move_to(p[0], p[1], grasp_z, duration=1.0)
        self.set_gripper(False)
        self.move_to(p[0], p[1], 0.22, duration=1.2)
        if self.data.body("cup").xpos[2] < 0.08:
            self.set_gripper(True)
            raise ToolError("Grasp of the cup failed.", hint="Check get_scene_state and try pick_cup again.")
        self.held = "cup"
        self._set_grip_weld(True)
        self._grasp_offset = self.data.body("cup").xpos[2] - self.data.site(self.tcp).xpos[2]
        return {"ok": True, "holding": "cup", "liquid_units": self.counts()["in_cup"]}

    def _plan_pour(self, c: np.ndarray):
        """Plan the whole pour before moving: try pouring directions around the radial one (away
        from the robot base) and keep the first whose IK chain is reachable and continuous for every
        tilt step. Returns (yaw, list of joint targets, one per 2-degree tilt step)."""
        radial = np.arctan2(c[1], c[0])
        steps = np.deg2rad(np.arange(0, np.rad2deg(MAX_TILT) + 1e-6, 2.0))
        candidates = [(dy, z) for z in (POUR_Z, POUR_Z + 0.03, POUR_Z - 0.02)
                      for dy in (0, 20, -20, 40, -40, 60, -60, 90, -90)]
        for dyaw, z in candidates:
            yaw = radial + np.deg2rad(dyaw)
            d = np.array([np.cos(yaw), np.sin(yaw)])
            xy = c[:2] - POUR_OFFSET * d
            target = np.array([xy[0], xy[1], z])
            q0, err = self._ik(target, R_des=self.down_rotation(yaw, 0.0))
            if err > 0.008:
                continue
            chain, q, ok = [q0], q0, True
            for t in steps[1:]:
                q_new, err = self._ik_once(target, yaw, q, self.down_rotation(yaw, POUR_DIR * t))
                if err > 0.008 or np.max(np.abs(q_new - q)) > 0.5:
                    ok = False
                    break
                chain.append(q_new); q = q_new
            if ok:
                return yaw, target, chain
        raise ToolError("No reachable pouring pose for this container.",
                        hint="The container may be too close to or too far from the robot.")

    def pour(self, target: str, units: int) -> dict:
        """Tilt the cup over `target` until `units` of liquid have landed there (closed loop)."""
        if self.held != "cup":
            raise ToolError("Not holding the cup.", hint="Call pick_cup() first.")
        if target not in BINS:
            raise ToolError(f"Unknown container '{target}'.", hint=f"Valid containers: {list(BINS)}")
        have = self.counts()["in_cup"]
        if units <= 0 or units > have:
            raise ToolError(f"Requested {units} units but the cup holds {have}.",
                            hint="Ask for an amount between 1 and what is in the cup.")
        c = self.data.body(target).xpos.copy()
        start = self.counts()[target]
        spill0 = self.counts()["spilled"]
        yaw, pose, chain = self._plan_pour(c)
        self.move_to(pose[0], pose[1], pose[2], yaw)
        # Closed loop, in the spirit of a real camera-measured pour: tilt quickly to just before
        # liquid flows, then in small steps while measuring what has left the cup. Stop early by the
        # amount that will still come out while tilting back (estimated from the recent flow rate).
        i = 30                                     # chain index of 60 degrees
        self._drive(chain[i], 0.6)
        # Tilt further only while nothing is flowing; while liquid flows, hold the angle and
        # watch. Back off once what has left the cup plus the expected lag reaches the target.
        history, still = [], 0
        while True:
            out_of_cup = have - self.counts()["in_cup"]   # landed + in flight + spilled
            history.append(out_of_cup)
            rate = (history[-1] - history[-3]) / 2 if len(history) >= 3 else 0.0
            if out_of_cup + 2.0 * rate >= units:
                break
            still = still + 1 if rate < 0.5 else 0
            if still >= 2:
                if i >= len(chain) - 1:
                    break                                 # fully tilted and nothing more comes out
                i += 1
                self._drive(chain[i], 0.06)
            self._settle(100)
        self._drive(chain[max(0, i - 20)], 0.2)    # quick back-off (~40 degrees) stops the flow
        self._drive(chain[0], 1.0)
        self._settle(600)
        k = self.counts()
        if not self._cup_in_hand():
            self.held = None
            self._set_grip_weld(False)
            self.set_gripper(True)
            raise ToolError("The cup slipped out of the gripper while pouring.",
                            hint="Call get_scene_state, then pick_cup again if it is upright.")
        poured = k[target] - start
        spilled = k["spilled"] - spill0
        res = {"ok": True, "requested": units, "poured": poured, "spilled": spilled,
               "error_units": poured - units, "left_in_cup": k["in_cup"]}
        if abs(poured - units) > max(3, 0.15 * units):
            res["warning"] = "Poured amount is off by more than 15%."
        return res

    def _cup_in_hand(self) -> bool:
        return np.linalg.norm(self.data.body("cup").xpos - self.data.site(self.tcp).xpos) < 0.06

    def _in_flight(self) -> int:
        P = self._ball_pos()
        cup = self.data.body("cup")
        local = (P - cup.xpos) @ cup.xmat.reshape(3, 3)
        in_cup = (np.linalg.norm(local[:, :2], axis=1) < CUP_R_IN + 0.002) & (local[:, 2] > -0.01) & (local[:, 2] < CUP_H + 0.01)
        return int(((P[:, 2] > BIN_H + 0.01) & ~in_cup).sum())

    def put_down_cup(self) -> dict:
        if self.held != "cup":
            raise ToolError("Not holding the cup.")
        p = getattr(self, "_cup_home", self.data.site(self.tcp).xpos.copy())   # back where it came from
        self.move_to(p[0], p[1], 0.22)
        self.move_to(p[0], p[1], CUP_H * 0.55 + 0.005, duration=1.2)
        self._set_grip_weld(False)
        self.set_gripper(True)
        self.move_to(p[0], p[1], 0.22, duration=0.8)
        self.held = None
        return {"ok": True}

    def call(self, tool: str, **kwargs) -> dict:
        fn = {"pick_cup": self.pick_cup, "pour": self.pour, "put_down_cup": self.put_down_cup,
              "go_home": self.go_home, "reset": lambda seed=None: self.reset(seed)}.get(tool)
        if fn is None:
            return super().call(tool, **kwargs)
        try:
            result = fn(**kwargs)
        except ToolError as e:
            result = {"ok": False, "error": str(e), "hint": e.hint}
        except TypeError as e:  # bad/missing arguments from a model
            result = {"ok": False, "error": f"bad arguments for {tool}: {e}", "hint": "check the tool parameter names"}
        self._log(tool, kwargs, result)
        return result

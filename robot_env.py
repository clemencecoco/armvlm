"""MuJoCo tabletop environment: a Franka Panda arm, colored cubes, and plates.

The environment owns all physics. server.py exposes it to an LLM through MCP tools,
and eval.py / gen_data.py drive it directly.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
MENAGERIE = Path(os.environ.get("MENAGERIE_DIR", HERE / "mujoco_menagerie"))
PANDA_DIR = MENAGERIE / "franka_emika_panda"
LOG_DIR = HERE / "logs"

CUBES = {"red_cube": (0.85, 0.15, 0.15), "green_cube": (0.15, 0.7, 0.2), "blue_cube": (0.15, 0.3, 0.85)}
PLATES = {"yellow_plate": (0.95, 0.8, 0.1), "purple_plate": (0.55, 0.2, 0.7)}
CUBE_HALF = 0.02
PLATE_RADIUS = 0.06

# Safe workspace for the gripper center (meters, robot base frame).
WORKSPACE = {"x": (0.25, 0.75), "y": (-0.4, 0.4), "z": (0.015, 0.55)}
SAFE_Z = 0.18          # travel height between points
GRIPPER_OPEN = 255.0   # actuator8 ctrl range is 0..255
GRIPPER_CLOSED = 0.0


class ToolError(Exception):
    """An error the agent should see and can recover from."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


def _prepare_panda_xml() -> Path:
    """Copy Menagerie's panda.xml with a TCP site added and the keyframe removed
    (the original keyframe has no entries for our free-floating cubes)."""
    src = PANDA_DIR / "panda.xml"
    if not src.exists():
        raise FileNotFoundError(
            f"{src} not found. Clone https://github.com/google-deepmind/mujoco_menagerie "
            f"into {MENAGERIE} or set MENAGERIE_DIR.")
    dst = PANDA_DIR / "panda_tcp.xml"
    text = src.read_text()
    text = re.sub(r"<keyframe>.*?</keyframe>", "", text, flags=re.S)
    text = re.sub(r'(<body name="hand"[^>]*>)', r'\1\n<site name="tcp" pos="0 0 0.1034" size="0.005" rgba="1 0 0 0.5"/>', text, count=1)
    if not dst.exists() or dst.read_text() != text:
        dst.write_text(text)
    return dst


def _scene_xml(panda_file: Path) -> str:
    bodies = []
    for name, rgb in CUBES.items():
        r, g, b = rgb
        bodies.append(f'''
    <body name="{name}" pos="0.5 0 {CUBE_HALF}">
      <freejoint name="{name}_joint"/>
      <geom type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" rgba="{r} {g} {b} 1"
            mass="0.05" friction="1.5 0.01 0.001" condim="4"/>
    </body>''')
    for name, rgb in PLATES.items():
        r, g, b = rgb
        bodies.append(f'''
    <body name="{name}" mocap="true" pos="0.5 0.2 0.003">
      <geom type="cylinder" size="{PLATE_RADIUS} 0.003" rgba="{r} {g} {b} 1" contype="0" conaffinity="0"/>
    </body>''')
    return f'''
<mujoco model="tabletop">
  <include file="{panda_file.name}"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <asset>
    <texture type="2d" name="grid" builtin="checker" rgb1="0.82 0.82 0.82" rgb2="0.74 0.74 0.74" width="300" height="300"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0.5 0 1.5" dir="0 0 -1" directional="true" castshadow="false"/>
    <geom name="floor" type="plane" size="2 2 0.05" material="floor"/>
    <camera name="overview" pos="1.05 0 0.65" xyaxes="0 1 0 -0.753 0 0.658" fovy="40"/>
    {"".join(bodies)}
  </worldbody>
</mujoco>'''


@dataclass
class StepResult:
    reached: bool
    error_m: float


class ArmEnv:
    SCENE_NAME = "tabletop_scene"
    ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
    HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])

    def __init__(self, seed: int | None = 0, log: bool = True, record: bool = False):
        panda = _prepare_panda_xml()
        scene = PANDA_DIR / f"{self.SCENE_NAME}.xml"   # must sit next to panda.xml so mesh paths resolve
        scene.write_text(self._build_xml(panda))
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.tcp = self.model.site("tcp").id
        self.qadr = np.array([self.model.joint(j).qposadr[0] for j in self.ARM_JOINTS])
        self.dadr = np.array([self.model.joint(j).dofadr[0] for j in self.ARM_JOINTS])
        self.lo = self.model.jnt_range[[self.model.joint(j).id for j in self.ARM_JOINTS], 0]
        self.hi = self.model.jnt_range[[self.model.joint(j).id for j in self.ARM_JOINTS], 1]
        self._renderer = None
        self.held: str | None = None
        self.record = record
        self.frames: list[np.ndarray] = []
        self._nstep = 0
        self.log_path = None
        if log:
            LOG_DIR.mkdir(exist_ok=True)
            self.log_path = LOG_DIR / f"actions_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        self.reset(seed)

    def _build_xml(self, panda_file: Path) -> str:
        return _scene_xml(panda_file)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None) -> dict:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.HOME_Q
        self.data.ctrl[:7] = self.HOME_Q
        self.data.ctrl[7] = GRIPPER_OPEN
        for f in ("finger_joint1", "finger_joint2"):
            self.data.qpos[self.model.joint(f).qposadr[0]] = 0.04
        # Place cubes and plates without overlaps.
        placed: list[np.ndarray] = []
        def sample(min_gap):
            for _ in range(500):
                p = np.array([rng.uniform(0.35, 0.65), rng.uniform(-0.3, 0.3)])
                if all(np.linalg.norm(p - q) > min_gap for q in placed):
                    placed.append(p)
                    return p
            raise RuntimeError("could not place objects")
        for name in PLATES:
            xy = sample(0.16)
            self.data.mocap_pos[self.model.body(name).mocapid[0]] = [xy[0], xy[1], 0.003]
        for name in CUBES:
            xy = sample(0.1)
            adr = self.model.joint(f"{name}_joint").qposadr[0]
            yaw = rng.uniform(-np.pi / 4, np.pi / 4)
            self.data.qpos[adr:adr + 7] = [xy[0], xy[1], CUBE_HALF, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.held = None
        mujoco.mj_forward(self.model, self.data)
        rec, self.record = self.record, False   # don't film objects settling after a reset
        self._settle(300)
        self.record = rec
        self.frames = []
        self._log("reset", {"seed": seed}, {"ok": True})
        return self.state()

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        objs = {}
        for name in CUBES:
            p = self.data.body(name).xpos
            objs[name] = {"position": [round(float(v), 3) for v in p], "held": self.held == name,
                          "on": self._on_which_plate(name)}
        plates = {n: {"position": [round(float(v), 3) for v in self.data.body(n).xpos]} for n in PLATES}
        g = self.data.site(self.tcp).xpos
        width = float(self.data.qpos[self.model.joint("finger_joint1").qposadr[0]] * 2)
        return {"objects": objs, "plates": plates,
                "gripper": {"position": [round(float(v), 3) for v in g], "opening_m": round(width, 3),
                            "holding": self.held},
                "workspace": WORKSPACE}

    def _on_which_plate(self, cube: str) -> str | None:
        p = self.data.body(cube).xpos
        for n in PLATES:
            q = self.data.body(n).xpos
            if np.linalg.norm(p[:2] - q[:2]) < PLATE_RADIUS and p[2] < 0.05:
                return n
        return None

    # ------------------------------------------------------------------ low level
    def _step(self):
        mujoco.mj_step(self.model, self.data)
        self._nstep += 1
        if self.record and self._nstep % 20 == 0:   # 25 fps at 2 ms timestep
            self.frames.append(self.render("overview").copy())

    def _settle(self, steps: int):
        for _ in range(steps):
            self._step()

    @staticmethod
    def down_rotation(yaw: float = 0.0, tilt: float = 0.0) -> np.ndarray:
        """Gripper pointing down, turned by yaw about world z, then tilted by `tilt` rad about
        the gripper's finger axis, so a held cup pours sideways past the fingers (used for pouring)."""
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])
        ct, st = np.cos(tilt), np.sin(tilt)
        Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])   # about the finger axis
        return R @ Ry

    def _ik(self, target: np.ndarray, yaw: float = 0.0, R_des: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """IK with restarts: start from the current pose, then from home, then from random seeds.
        Returns the solution closest to the current pose among those that converge."""
        rng = np.random.default_rng(0)
        seeds = [self.data.qpos[self.qadr].copy(), self.HOME_Q.copy()]
        seeds += [self.HOME_Q + rng.uniform(-0.6, 0.6, 7) for _ in range(6)]
        best_q, best_err = None, np.inf
        for q0 in seeds:
            q, err = self._ik_once(target, yaw, q0, R_des)
            if err < 1e-2:
                return q, err
            if err < best_err:
                best_q, best_err = q, err
        return best_q, best_err

    def _ik_once(self, target: np.ndarray, yaw: float, q0: np.ndarray, R_des: np.ndarray | None = None,
                 iters: int = 300) -> tuple[np.ndarray, float]:
        """Damped least-squares IK for the TCP: position = target, gripper pointing down."""
        d = mujoco.MjData(self.model)
        d.qpos[:] = self.data.qpos
        d.qpos[self.qadr] = np.clip(q0, self.lo, self.hi)
        if R_des is None:
            R_des = self.down_rotation(yaw)
        jacp = np.zeros((3, self.model.nv)); jacr = np.zeros((3, self.model.nv))
        err_pos = np.inf
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            pos = d.site(self.tcp).xpos
            R = d.site(self.tcp).xmat.reshape(3, 3)
            e_pos = target - pos
            e_rot = 0.5 * (np.cross(R[:, 0], R_des[:, 0]) + np.cross(R[:, 1], R_des[:, 1]) + np.cross(R[:, 2], R_des[:, 2]))
            err_pos = float(np.linalg.norm(e_pos))
            if err_pos < 1e-3 and np.linalg.norm(e_rot) < 1e-2:
                break
            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.tcp)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            e = np.concatenate([e_pos, e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = d.qpos[self.qadr] + np.clip(dq, -0.2, 0.2)
            d.qpos[self.qadr] = np.clip(q, self.lo, self.hi)
        return d.qpos[self.qadr].copy(), err_pos

    def _drive(self, q_goal: np.ndarray, duration: float = 1.0):
        q0 = self.data.ctrl[:7].copy()
        n = max(1, int(duration / self.model.opt.timestep))
        for i in range(n):
            a = (i + 1) / n
            a = a * a * (3 - 2 * a)  # smoothstep
            self.data.ctrl[:7] = q0 + a * (q_goal - q0)
            self._step()
        self._settle(150)

    def _check_workspace(self, p: np.ndarray):
        for i, ax in enumerate("xyz"):
            lo, hi = WORKSPACE[ax]
            if not lo <= p[i] <= hi:
                raise ToolError(f"Target {ax}={p[i]:.3f} m is outside the safe workspace [{lo}, {hi}].",
                                hint="Choose a point inside the workspace returned by get_scene_state.")

    # ------------------------------------------------------------------ primitives
    def move_to(self, x: float, y: float, z: float, yaw: float = 0.0, duration: float = 1.2) -> dict:
        p = np.array([x, y, z], dtype=float)
        self._check_workspace(p)
        q, err = self._ik(p, yaw)
        if err > 0.01:
            raise ToolError(f"No IK solution within 1 cm of {p.round(3).tolist()} (best {err*100:.1f} cm).",
                            hint="Try a point closer to the robot base or at a different height.")
        self._drive(q, duration)
        actual = self.data.site(self.tcp).xpos.copy()
        return {"ok": True, "reached": [round(float(v), 3) for v in actual],
                "error_cm": round(float(np.linalg.norm(actual - p)) * 100, 2)}

    def set_gripper(self, open_: bool) -> dict:
        self.data.ctrl[7] = GRIPPER_OPEN if open_ else GRIPPER_CLOSED
        self._settle(400)
        if open_:
            self.held = None
        return {"ok": True, "opening_m": self.state()["gripper"]["opening_m"]}

    def _cube_yaw(self, name: str) -> float:
        R = self.data.body(name).xmat.reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)  # cube is symmetric every 90 deg

    # ------------------------------------------------------------------ skills
    def pick(self, obj: str) -> dict:
        if obj not in CUBES:
            raise ToolError(f"Unknown object '{obj}'.", hint=f"Valid objects: {list(CUBES)}")
        if self.held:
            raise ToolError(f"Already holding {self.held}.", hint="Call place(...) or open_gripper() first.")
        p = self.data.body(obj).xpos.copy()
        yaw = self._cube_yaw(obj)
        self.set_gripper(True)
        self.move_to(p[0], p[1], SAFE_Z, yaw)
        self.move_to(p[0], p[1], p[2] + 0.005, yaw, duration=0.8)
        self.set_gripper(False)
        self.move_to(p[0], p[1], SAFE_Z, yaw, duration=0.8)
        lifted = self.data.body(obj).xpos[2] > 0.08
        if not lifted:
            self.set_gripper(True)
            raise ToolError(f"Grasp of {obj} failed: the object did not lift.",
                            hint="Call get_scene_state to see where it is now, then try pick again.")
        self.held = obj
        return {"ok": True, "holding": obj}

    def place(self, target: str) -> dict:
        if not self.held:
            raise ToolError("Not holding anything.", hint="Call pick(object) first.")
        if target not in PLATES:
            raise ToolError(f"Unknown target '{target}'.", hint=f"Valid targets: {list(PLATES)}")
        obj = self.held
        q = self._free_spot(target, obj)
        self.move_to(q[0], q[1], SAFE_Z)
        self.move_to(q[0], q[1], CUBE_HALF + 0.025, duration=0.8)
        self.set_gripper(True)
        self.move_to(q[0], q[1], SAFE_Z, duration=0.8)
        self._settle(300)
        on = self._on_which_plate(obj)
        if on != target:
            raise ToolError(f"{obj} did not end up on {target} (it is on {on}).",
                            hint="Check get_scene_state and retry pick/place.")
        return {"ok": True, "placed": obj, "on": target}

    def _free_spot(self, plate: str, obj: str) -> np.ndarray:
        """Where to set a cube down: the plate center if it's empty, otherwise the spot on a small
        ring around the center that is farthest from the cubes already there (so cubes don't stack)."""
        c = self.data.body(plate).xpos.copy()
        others = [self.data.body(n).xpos[:2] for n in CUBES if n != obj and self._on_which_plate(n) == plate]
        if not others:
            return c
        best, best_d = c, -1.0
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            p = c.copy(); p[:2] += 0.036 * np.array([np.cos(a), np.sin(a)])
            d = min(np.linalg.norm(p[:2] - o) for o in others)
            if d > best_d:
                best, best_d = p, d
        return best

    def go_home(self) -> dict:
        self._drive(self.HOME_Q, 1.2)
        return {"ok": True}

    # ------------------------------------------------------------------ camera
    def render(self, camera: str = "overview", width: int = 640, height: int = 480) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def save_video(self, path: str) -> dict:
        if not self.frames:
            return {"ok": False, "error": "Nothing recorded.", "hint": "Start the server with RECORD=1 and run some actions first."}
        import imageio
        imageio.mimsave(path, self.frames, fps=25)
        n = len(self.frames)
        self.frames = []
        return {"ok": True, "path": str(path), "seconds": round(n / 25, 1)}

    # ------------------------------------------------------------------ logging
    def _log(self, tool: str, args: dict, result: dict):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"t": time.time(), "tool": tool, "args": args, "result": result}) + "\n")

    def call(self, tool: str, **kwargs) -> dict:
        """Run one skill with error handling and logging. Errors come back as data, not exceptions."""
        fn = {"move_to": self.move_to, "pick": self.pick, "place": self.place, "go_home": self.go_home,
              "open_gripper": lambda: self.set_gripper(True), "close_gripper": lambda: self.set_gripper(False),
              "reset": lambda seed=None: self.reset(seed)}.get(tool)
        if fn is None:
            result = {"ok": False, "error": f"unknown tool {tool}"}
        else:
            try:
                result = fn(**kwargs)
            except ToolError as e:
                result = {"ok": False, "error": str(e), "hint": e.hint}
            except TypeError as e:  # bad/missing arguments from a model
                result = {"ok": False, "error": f"bad arguments for {tool}: {e}", "hint": "check the tool parameter names"}
        self._log(tool, kwargs, result)
        return result

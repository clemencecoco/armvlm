"""MCP server that lets an LLM (Claude Desktop, Claude Code, or your own VLM agent)
control a simulated Franka Panda arm in MuJoCo.

Run:  python server.py            (stdio transport, for Claude Desktop / Claude Code)
"""
from __future__ import annotations

import io
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")   # headless rendering on Linux / Sol

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as Server, Image
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server, Image

from PIL import Image as PILImage

from robot_env import ArmEnv, CUBES, PLATES

server = Server(
    "mujoco-arm",
    instructions=(
        "You control a Franka Panda robot arm in a MuJoCo simulation. "
        f"Objects: {list(CUBES)}. Targets: {list(PLATES)}. "
        "Always call get_scene_state first. Prefer pick/place over raw move_to. "
        "Every tool returns ok=true/false; if ok is false, read 'hint' and recover "
        "(for example re-check the scene and retry) instead of giving up."
    ),
)
env = ArmEnv(seed=int(os.environ.get("SCENE_SEED", 0)), record=os.environ.get("RECORD") == "1")


@server.tool()
def get_scene_state() -> dict:
    """Positions (meters, robot base frame) of all cubes, plates, and the gripper, plus what is held."""
    return env.state()


@server.tool()
def get_camera_image() -> Image:
    """Render the scene from the overview camera and return it as a PNG image."""
    buf = io.BytesIO()
    PILImage.fromarray(env.render("overview")).save(buf, format="PNG")
    return Image(data=buf.getvalue(), format="png")


@server.tool()
def pick(obj: str) -> dict:
    """Grasp a cube and lift it. obj is one of the cube names from get_scene_state."""
    return env.call("pick", obj=obj)


@server.tool()
def place(target: str) -> dict:
    """Put the held cube down on a plate. target is one of the plate names."""
    return env.call("place", target=target)


@server.tool()
def move_to(x: float, y: float, z: float) -> dict:
    """Move the gripper center to (x, y, z) meters with the gripper pointing down.
    Rejected if outside the safe workspace."""
    return env.call("move_to", x=x, y=y, z=z)


@server.tool()
def open_gripper() -> dict:
    """Open the gripper (releases anything held)."""
    return env.call("open_gripper")


@server.tool()
def close_gripper() -> dict:
    """Close the gripper."""
    return env.call("close_gripper")


@server.tool()
def go_home() -> dict:
    """Return the arm to its home pose."""
    return env.call("go_home")


@server.tool()
def reset_scene(seed: int = 0) -> dict:
    """Randomize object positions with the given seed and return the new scene state."""
    return env.call("reset", seed=seed)


@server.tool()
def save_recording(filename: str = "demo.mp4") -> dict:
    """Save everything the arm did since the last save as an MP4 in the videos/ folder (needs RECORD=1)."""
    from pathlib import Path
    out = Path(__file__).resolve().parent / "videos"
    out.mkdir(exist_ok=True)
    return env.save_video(str(out / Path(filename).name))


if __name__ == "__main__":
    server.run()

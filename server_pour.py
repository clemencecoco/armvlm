"""MCP server for the pouring scene: grasp a cup of liquid (simulated with small spheres) and
pour a measured amount into one of three containers.

Run:  python server_pour.py   (stdio; add to Claude Code / Claude Desktop like server.py)
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as Server, Image
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server, Image

from PIL import Image as PILImage

from pour_env import PourEnv, BINS, N_BALLS

server = Server(
    "mujoco-pour",
    instructions=(
        "You control a Franka Panda arm in MuJoCo. A cup holds liquid measured in units "
        f"(full cup = {N_BALLS} units). Containers: {list(BINS)}. "
        "Call get_scene_state first, then pick_cup, then pour(container, units). "
        "pour is closed loop and reports what actually landed; if ok is false, read 'hint' and recover."
    ),
)
env = PourEnv(seed=int(os.environ.get("SCENE_SEED", 0)), record=os.environ.get("RECORD") == "1")


@server.tool()
def get_scene_state() -> dict:
    """Cup position and how much liquid it holds, each container's position and contents, spills."""
    return env.state()


@server.tool()
def get_camera_image() -> Image:
    """Render the scene from the overview camera as a PNG."""
    buf = io.BytesIO()
    PILImage.fromarray(env.render("overview")).save(buf, format="PNG")
    return Image(data=buf.getvalue(), format="png")


@server.tool()
def pick_cup() -> dict:
    """Grasp the cup and lift it."""
    return env.call("pick_cup")


@server.tool()
def pour(container: str, units: int) -> dict:
    """Pour `units` of liquid into `container`, measuring as it pours and stopping near the target.
    Returns requested, poured, spilled, and what is left in the cup."""
    return env.call("pour", target=container, units=units)


@server.tool()
def put_down_cup() -> dict:
    """Put the cup back where it was picked up."""
    return env.call("put_down_cup")


@server.tool()
def go_home() -> dict:
    """Return the arm to its home pose."""
    return env.call("go_home")


@server.tool()
def reset_scene(seed: int = 0) -> dict:
    """Refill the cup and randomize positions with the given seed."""
    return env.call("reset", seed=seed)


@server.tool()
def save_recording(filename: str = "pour.mp4") -> dict:
    """Save everything since the last save as an MP4 in videos/ (needs RECORD=1)."""
    out = Path(__file__).resolve().parent / "videos"
    out.mkdir(exist_ok=True)
    return env.save_video(str(out / Path(filename).name))


if __name__ == "__main__":
    server.run()

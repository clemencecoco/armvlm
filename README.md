# ArmVLM: language to robot actions with a fine-tuned VLM and MCP

You give it a sentence and a camera image. A small vision-language model (Qwen2-VL-2B, LoRA fine-tuned)
turns them into a plan of tool calls. An MCP server then runs the plan on a Franka Panda arm in MuJoCo.

<p align="center"><img src="docs/demo_vlm.gif" width="720" alt="Instruction, model plan and robot execution"></p>

Left: the image and instruction the model gets, and the plan it writes. Right: the robot carrying out the
plan. Bottom left: what a text-only baseline does without seeing the image.

<p align="center"><img src="docs/architecture.png" width="860" alt="Pipeline"></p>

## Results

Scored on the same 300 held-out tasks (scenes never seen in training):

<p align="center"><img src="docs/results_chart.png" width="860" alt="Results"></p>

| Planner | Valid JSON | Exact plan | Task success in sim |
| --- | --- | --- | --- |
| Qwen2-VL-2B, not fine-tuned | 94.3% | 51.3% | 52.7% |
| Text-only baseline (never sees the image) | 100% | 67.3% | 79.7% |
| **Qwen2-VL-2B + LoRA** | **100%** | **96.7%** | **98.7%** |

- **Fine-tuning** turns a model that fails half the time into one that almost never does.
- **The image matters.** Instructions like "the cube closest to the yellow plate" can't be solved from text, and
  the fine-tuned model beats the text-only baseline by 19 points. It also refuses impossible requests
  ("pick up the white cube" when there is none) instead of making something up.
- **Task success counts what actually happens in the simulator**, not just string matching. A plan can
  differ from the reference and still succeed, which is why some success numbers are higher than the exact-plan numbers.

The robot skills, measured without any model:
- **Pick and place:** 100/100 over random scenes (`eval_skills.py`).
- **Pouring a measured amount:** 12/12 completed, mean error 2.3 of 80 units, 83% within 3 units, nothing spilled (`eval_pour.py`).

<p align="center"><img src="docs/pour_demo.gif" width="480" alt="Pouring demo"></p>

## How it works

**Robot side (`robot_env.py`, `pour_env.py`).** A Franka Panda from MuJoCo Menagerie with a TCP site.
Damped least-squares IK restarts from several seeds when it gets stuck. Grasps use the real fingers.
Every skill returns `{"ok": false, "error", "hint"}` instead of crashing, so an LLM caller can read the
error and retry. The same goes for bad arguments: a model that writes `pick(target=...)` gets an
error back, not a crash.

**MCP servers (`server.py`, `server_pour.py`).** These expose the skills as tools: `get_scene_state`,
`get_camera_image`, `pick`, `place`, `move_to`, `open_gripper`, `close_gripper`, `go_home`, `reset_scene`,
`save_recording`. The pouring server has `pick_cup`, `pour(container, units)` and `put_down_cup`.
Any MCP client (Claude Desktop, Claude Code, or the fine-tuned model) can drive the robot.

**Data (`tasks.py`, `gen_data.py`).** 1,500 random scenes with 3 instructions each, in English and Chinese.
That's 4,050 training and 450 test examples, with test scenes kept separate. Each example is an image plus an
instruction, with a JSON plan as the target. Many instructions need the image: "the leftmost cube", "the cube
closest to the purple plate", "put all the cubes on...", and requests for objects that don't exist.

**Fine-tuning (`vlm/`).** LoRA (rank 16, all linear layers) on Qwen2-VL-2B-Instruct with LLaMA-Factory:
3 epochs, lr 1e-4, bf16, one A100 on ASU's Sol cluster, about 28 minutes.

**Evaluation (`eval_plans.py`).** Checks three things: valid JSON, an exact plan match, and whether running
the plan in the simulator reaches the goal state.

**Pouring.** MuJoCo has no fluid solver, so the liquid is 80 small spheres. The skill plans the full tilt
before moving, keeping only pour directions where IK stays reachable and continuous at every 2° step.
It then tilts quickly to 60° and only tilts further while nothing is flowing. It stops early to account
for the liquid still in flight, like a camera-measured pour on a real arm would.

## Run it

```bash
./setup.sh                  # installs packages, downloads the Panda model, runs a smoke test
python eval_skills.py       # pick+place success over random scenes
python eval_pour.py         # pouring accuracy
python test_client.py       # MCP round trip
```

Connect it to Claude Code and give instructions in plain language:
```bash
claude mcp add mujoco-arm -- python3 /ABSOLUTE/PATH/mcp-mujoco-arm/server.py
```
Or add it to Claude Desktop under Settings > Developer > Edit Config:
```json
{"mcpServers": {"mujoco-arm": {"command": "/ABSOLUTE/PATH/python3",
  "args": ["/ABSOLUTE/PATH/mcp-mujoco-arm/server.py"], "env": {"RECORD": "1"}}}}
```

Reproduce the fine-tune on a SLURM cluster (written for ASU Sol, about 1 hour on one A100):
```bash
sbatch vlm/sol_train.sbatch
python make_demo.py --data data --pred preds_lora.jsonl --out demo_vlm.mp4   # the demo video above
```

## Files

| File | What it does |
| --- | --- |
| `robot_env.py`, `pour_env.py` | Scenes, IK, pick/place and pouring skills, error hints, action logs, video recording |
| `server.py`, `server_pour.py` | MCP servers exposing the skills as tools |
| `tasks.py`, `gen_data.py` | Instruction generator and dataset builder (LLaMA-Factory ShareGPT format) |
| `eval_plans.py` | Plan scoring: valid JSON, exact match, success when executed in sim; text-only baseline |
| `eval_skills.py`, `eval_pour.py`, `smoke_test.py` | Skill checks without any model |
| `test_client.py`, `test_client_pour.py` | MCP round-trip tests |
| `vlm/` | Qwen2-VL inference, LoRA config, Sol SLURM job |
| `make_demo.py` | Renders the demo video from a predictions file |

## Limitations

- Everything runs in simulation, and the scenes are simple (colored cubes and plates, fixed camera).
- The liquid is rigid spheres. Once the lift is verified, a weld constraint keeps the cup from slipping in the grip at steep tilts.
- The model writes the whole plan up front from one image. It does not yet re-plan from tool feedback mid-task.

Built by Chenhua (Avery) Wu.

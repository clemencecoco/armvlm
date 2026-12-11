"""Quick check without any LLM: pick each cube and place it on a plate."""
import sys
from robot_env import ArmEnv

env = ArmEnv(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
print(env.state())
for cube, plate in [("red_cube", "yellow_plate"), ("blue_cube", "purple_plate")]:
    print("pick", cube, env.call("pick", obj=cube))
    print("place", plate, env.call("place", target=plate))
print("bad target:", env.call("move_to", x=1.5, y=0, z=0.2))
print(env.state()["objects"])

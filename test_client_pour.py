"""Call server_pour.py over MCP like Claude would (no LLM needed)."""
import asyncio, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(command=sys.executable, args=["server_pour.py"], env={"RECORD": "1", "MUJOCO_GL": "egl"} if sys.platform.startswith("linux") else {"RECORD": "1"})
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            print("tools:", [t.name for t in (await s.list_tools()).tools])
            for name, args in [("pick_cup", {}), ("pour", {"container": "green_bin", "units": 20}),
                               ("pour", {"container": "red_bin", "units": 500}), ("put_down_cup", {}),
                               ("save_recording", {"filename": "pour_demo.mp4"})]:
                c = (await s.call_tool(name, args)).content[0]
                print(name, args, "->", " ".join(c.text.split()) if c.type == "text" else c.type)

asyncio.run(main())

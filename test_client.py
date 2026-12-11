"""Talk to server.py over MCP like Claude would, without needing an LLM.
Checks that the tools are listed and work end to end."""
import asyncio, json, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", [t.name for t in tools.tools])
            for name, args in [("get_scene_state", {}), ("pick", {"obj": "red_cube"}),
                               ("place", {"target": "yellow_plate"}), ("move_to", {"x": 2, "y": 0, "z": 0.2}),
                               ("get_camera_image", {})]:
                res = await s.call_tool(name, args)
                c = res.content[0]
                print(name, "->", c.type, (c.text[:160] if c.type == "text" else f"{len(c.data)} bytes"))

asyncio.run(main())

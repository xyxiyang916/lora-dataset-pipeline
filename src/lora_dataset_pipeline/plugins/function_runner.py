"""Run one request against a user-configured Python function provider."""
from contextlib import redirect_stdout
import json
import runpy
import sys


def main():
    req = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        plugin = runpy.run_path(sys.argv[1])
        if req["method"] in {"list", "list_tools"}:
            discover = plugin.get("list_tools")
            result = discover() if discover is not None else plugin["TOOLS"]
        elif req["method"] in {"call", "call_tool"}:
            call = plugin.get("call_tool") or plugin["call"]
            result = call(req["name"], req["arguments"])
        else:
            raise ValueError("Unknown plugin method")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

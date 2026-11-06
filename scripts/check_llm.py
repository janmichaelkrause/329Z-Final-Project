"""Check that the API key works and the model can call tools. Needs no graph or benchmark install.

  python scripts/check_llm.py                          # default: openai/gpt-6-luna via OpenRouter
  python scripts/check_llm.py --model openai/gpt-6-sol
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wikiagent.llm import LLMClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

CLICK = {
    "name": "click_link",
    "description": "Move to the linked page with this index.",
    "parameters": {"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]},
}
PROMPT = """Target page: Ferrari
Current page: Banana

Links on this page:
0: Plantain
1: Fruit
2: Southeast Asia
3: Banana bread

Pick the link most likely to lead toward the target, by calling click_link."""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/gpt-6-luna")
    p.add_argument("--provider", choices=["openrouter", "openai", "anthropic"])
    p.add_argument("--reasoning-effort")
    args = p.parse_args()
    load_dotenv(ROOT / ".env")

    llm = LLMClient(args.model, provider=args.provider, reasoning_effort=args.reasoning_effort, max_tokens=2048)
    print(f"Calling {llm.model} via {llm.provider} (reasoning effort: {llm.reasoning_effort})...")
    resp = llm.chat("You are playing WikiRace.", [llm.user_message(PROMPT)], [CLICK])
    print("text:      ", (resp.text or "").strip()[:300] or "(none)")
    print("tool calls:", [(c.name, c.args) for c in resp.tool_calls] or "(none)")
    print(f"tokens:     {resp.input_tokens} in, {resp.output_tokens} out")
    print("cost:      ", f"${resp.cost:.6f}" if resp.cost is not None else "not reported")
    if not resp.tool_calls:
        sys.exit("The model answered without calling the tool. The tool agent may not work with this model.")
    print("OK")


if __name__ == "__main__":
    main()

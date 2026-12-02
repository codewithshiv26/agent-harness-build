# agent-harness-build

A small AI agent harness built step by step in Python, using the Groq API
(OpenAI-compatible) with the `openai` library.

## Versions

| File | What it adds |
|------|--------------|
| `v0.py` | Basic chat with a model |
| `v1.py` | Tool calling (one round) |
| `v2.py` | Agent loop (multiple tool calls per question) |
| `v3.py` | MCP: tools from external servers |
| `v4.py` | Long-term memory in `memory.md` |
| `agent.py` | All of the above combined |

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and clone this repo.
2. Create a `.env` file in the project root:

       GROQ_API_KEY=your-key-here

3. Install dependencies and run:

       uv sync
       uv run python src/agent_harness_build/agent.py

## What I learned

- How tool calling works (schemas + executing functions)
- The agent loop: call model, run tools, repeat
- MCP servers as plug-in tools
- File-based long-term memory

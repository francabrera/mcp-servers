# qiskit-ibm-runtime-mcp-server examples

These examples build a LangChain agent that uses the qiskit-ibm-runtime-mcp-server server to work with the
IBM Quantum Platform. The agent connects to the server over MCP (Model Context Protocol).

| File | Description |
|------|-------------|
| [`langchain_agent.ipynb`](langchain_agent.ipynb) | Jupyter notebook. A step-by-step tutorial. |
| [`langchain_agent.py`](langchain_agent.py) | Python script. A command-line agent that supports several LLM providers. |

## What the agent can do

The agent can use every tool the server has: accounts and plans, instances, usage analytics,
jobs and sessions, backends and calibration, qubit layouts, charts, and the IBM Quantum
documentation. The [README](../README.md#what-you-can-ask) has example prompts, and the
[reference](../docs/README.md#available-tools) lists the tools.

## Supported LLM providers

| Provider | Package | Required environment variables |
|----------|---------|--------------------------------|
| OpenAI | `langchain-openai` | `OPENAI_API_KEY` |
| Anthropic | `langchain-anthropic` | `ANTHROPIC_API_KEY` |
| Google | `langchain-google-genai` | `GOOGLE_API_KEY` |
| Ollama | `langchain-ollama` | None (runs locally) |
| Watsonx | `langchain-ibm` | `WATSONX_APIKEY`, `WATSONX_PROJECT_ID` |
| OpenAI-compatible | `langchain-openai` | `OPENAI_COMPATIBLE_BASE_URL` |
| OpenAI-completions | `langchain-openai` | `OPENAI_COMPATIBLE_BASE_URL` |

The examples have no default model, because model names change often. Choose a model your
provider offers that supports tool calling, and pass it with `--model` or set `LLM_MODEL`.

The `openai-completions` provider uses the legacy `/completions` endpoint. This endpoint does
not support native tool calling, so the agent can do less with it.

## Architecture

```
┌─────────────┐         MCP          ┌──────────────────────────────────┐
│  LangChain  │ ◄──────────────────► │  qiskit-ibm-runtime-mcp-server   │
│    Agent    │                      │                                  │
└─────────────┘                      │  ┌────────────────────────────┐  │
                                     │  │ IAM + Quantum Compute API  │  │
                                     │  └────────────────────────────┘  │
                                     │               │                  │
                                     └───────────────│──────────────────┘
                                                     ▼
                                            ┌─────────────────┐
                                            │  IBM Quantum    │
                                            │   Platform      │
                                            └─────────────────┘
```

## Setup

1. Install the MCP server with `pip install qiskit-ibm-runtime-mcp-server` (see
   [Install](../README.md#install) in the main README), and make sure the
   `qiskit-ibm-runtime-mcp-server` command is on your `PATH`. The examples need Python 3.11 or
   later.

2. Install the LangChain packages, plus at least one provider package:

   ```bash
   pip install "langchain[mcp]" python-dotenv

   pip install langchain-openai       # OpenAI, OpenAI-compatible, OpenAI-completions
   pip install langchain-anthropic    # Anthropic Claude
   pip install langchain-google-genai # Google Gemini
   pip install langchain-ollama       # Local Ollama
   pip install langchain-ibm          # IBM Watsonx
   ```

3. Set the environment variables, or put them in a `.env` file:

   ```bash
   # Required. The model your provider runs, unless you pass --model to the script.
   export LLM_MODEL="your-model-name"

   # Required. The server exchanges this key for IAM bearer tokens.
   export IBM_CLOUD_API_KEY="your-ibm-cloud-api-key"

   # Recommended. The default instance CRN (Cloud Resource Name). If you do not set it,
   # each instance-scoped tool call needs an instance_crn. To find your CRNs, call
   # instance_list, or open Instances at https://quantum.cloud.ibm.com/.
   export IBM_QUANTUM_SERVICE_CRN="your-instance-crn"

   # The key for your LLM provider. Ollama needs no key.
   export OPENAI_API_KEY="your-openai-api-key"
   export ANTHROPIC_API_KEY="your-anthropic-api-key"
   export GOOGLE_API_KEY="your-google-api-key"

   # Watsonx. WATSONX_URL is optional, and the value below is the default.
   export WATSONX_APIKEY="your-watsonx-api-key"
   export WATSONX_PROJECT_ID="your-project-id"
   export WATSONX_URL="https://us-south.ml.cloud.ibm.com"

   # OpenAI-compatible and OpenAI-completions. The API key is optional.
   export OPENAI_COMPATIBLE_BASE_URL="https://your-api-endpoint.com/v1"
   export OPENAI_COMPATIBLE_API_KEY="your-api-key"
   ```

To get an IBM Cloud API key:

1. Log in to the [IBM Cloud console](https://cloud.ibm.com/).
2. Go to **Manage → Access (IAM) → API keys**.
3. Create a personal API key, or use an existing one.

## Running the notebook

```bash
jupyter notebook langchain_agent.ipynb
```

Set `MODEL` in the notebook, or `LLM_MODEL` in your environment. The notebook has a cell for
each LLM provider, so run only the cell for your provider. It also
has example queries and a cell for your own questions.

## Running the script

```bash
cd examples

# Interactive mode. The default provider is OpenAI.
python langchain_agent.py --model your-model-name

# Another provider
python langchain_agent.py --provider anthropic --model your-model-name
python langchain_agent.py --provider google --model your-model-name
python langchain_agent.py --provider watsonx --model your-model-id

# Local Ollama. First pull the model with "ollama pull your-model-name".
python langchain_agent.py --provider ollama --model your-model-name

# An OpenAI-compatible API, such as vLLM (/chat/completions)
python langchain_agent.py --provider openai-compatible --model your-model-name

# The legacy /completions endpoint (no native tool calling)
python langchain_agent.py --provider openai-completions --model your-model-name

# Run one query and exit, with the model from LLM_MODEL
export LLM_MODEL=your-model-name
python langchain_agent.py --single
python langchain_agent.py --provider anthropic --single
```

Example questions:

- "What quantum backends are available on my instance?"
- "Is ibm_kingston operational right now?"
- "Show me my recent quantum jobs."
- "What's the status of job abc123?"
- "How much usage do I have left on this instance?"
- "List the accounts I have access to."

## Using the script as a library

You can call the agent from your own async code:

```python
import asyncio
from langchain_agent import (
    get_mcp_client,
    create_quantum_agent_with_session,
    run_agent_query,
)


async def main():
    # One session for all tool calls, so the server starts only once.
    mcp_client = get_mcp_client()
    async with mcp_client.session("qiskit-ibm-runtime-mcp-server") as session:
        agent = await create_quantum_agent_with_session(
            session, provider="openai", model="your-model-name"
        )
        response = await run_agent_query(agent, "List all available quantum backends")
        print(response)


asyncio.run(main())
```

## Customizing the agent

To use your own system prompt or LLM, build the agent yourself:

```python
import asyncio
import os
from fastmcp.client.transports import StdioTransport
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver


async def create_custom_agent():
    adapter = MCPAdapter(
        StdioTransport(
            command="qiskit-ibm-runtime-mcp-server",
            args=[],
            env={
                "IBM_CLOUD_API_KEY": os.getenv("IBM_CLOUD_API_KEY", ""),
                "IBM_QUANTUM_SERVICE_CRN": os.getenv("IBM_QUANTUM_SERVICE_CRN", ""),
            },
        )
    )

    # One connection for all tool calls, so the server starts only once.
    async with adapter:
        tools = await adapter.list_tools()
        system_prompt = "You are a quantum computing expert assistant..."
        llm = ChatOpenAI(model="your-model-name", temperature=0)
        # The checkpointer lets a run that stopped for a confirmation prompt resume
        agent = create_agent(llm, tools, system_prompt=system_prompt, checkpointer=InMemorySaver())
        # Use the agent inside the async with block.


asyncio.run(create_custom_agent())
```

## Troubleshooting

**"MCP server not found"**

Make sure `qiskit-ibm-runtime-mcp-server` is installed and on your `PATH`. To check, run `qiskit-ibm-runtime-mcp-server`
directly.

**"Authentication failed"**

Check that your `IBM_CLOUD_API_KEY` is correct and has not expired.

**"missing_instance" errors**

Set `IBM_QUANTUM_SERVICE_CRN` to a default instance CRN, or pass `instance_crn` on the tool call. To
see the CRNs in your account, call `instance_list`.

**"Connection timeout"**

The server can take a few seconds to start. If the timeout continues, check your network
connection to IBM Cloud.

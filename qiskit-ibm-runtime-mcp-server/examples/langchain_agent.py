# This code is part of Qiskit.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""
LangChain Agent Example with Qiskit IBM Runtime MCP Server

This example demonstrates how to create an AI agent using LangChain that
connects to the qiskit-ibm-runtime-mcp-server via the Model Context Protocol (MCP).

The agent can interact with the IBM Quantum Platform through the MCP server, which
provides tools for listing backends, managing jobs and sessions, checking usage, and more.

Supported LLM Providers:
    - OpenAI (default): pip install langchain-openai
    - Anthropic: pip install langchain-anthropic
    - Ollama (local): pip install langchain-ollama
    - Google: pip install langchain-google-genai
    - Watsonx: pip install langchain-ibm
    - OpenAI-compatible (/chat/completions): pip install langchain-openai
    - OpenAI-completions (/completions, limited agent support): pip install langchain-openai

Requirements:
    pip install "langchain[mcp]" python-dotenv
    pip install <provider-package>  # See above for your chosen provider

Usage:
    Every run needs a model: pass --model, or set LLM_MODEL. Use a model your provider
    offers that supports tool calling. The script has no default model, because model
    names change often.

    # With OpenAI (default)
    export OPENAI_API_KEY="your-api-key"
    python langchain_agent.py --model your-model-name

    # With Anthropic
    export ANTHROPIC_API_KEY="your-api-key"
    python langchain_agent.py --provider anthropic --model your-model-name

    # With Ollama (local, no API key needed)
    python langchain_agent.py --provider ollama --model your-model-name

    # With Google
    export GOOGLE_API_KEY="your-api-key"
    python langchain_agent.py --provider google --model your-model-name

    # With Watsonx
    export WATSONX_APIKEY="your-watsonx-api-key"
    export WATSONX_PROJECT_ID="your-project-id"
    python langchain_agent.py --provider watsonx --model your-model-id

    # With OpenAI-compatible chat API (e.g., vLLM /chat/completions)
    export OPENAI_COMPATIBLE_API_KEY="your-api-key"
    export OPENAI_COMPATIBLE_BASE_URL="https://your-api-endpoint.com/v1"
    python langchain_agent.py --provider openai-compatible --model your-model-name

    # With OpenAI-compatible completions API (/completions endpoint)
    # Note: Limited agent support - no native tool calling
    export OPENAI_COMPATIBLE_BASE_URL="https://your-api-endpoint.com/v1"
    python langchain_agent.py --provider openai-completions --model your-model-name
"""

import argparse
import asyncio
import os
import uuid
from typing import Any

from dotenv import load_dotenv
from fastmcp.client.transports import StdioTransport
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


# Load environment variables
load_dotenv()

SYSTEM_PROMPT = """You are a helpful assistant with access to the IBM Quantum Platform
through the Qiskit IBM Runtime MCP server.

You can help users:
- List quantum backends and their status, properties, and configuration (backend_list,
  backend_get_status, backend_get_properties, backend_get_configuration)
- List IBM Quantum instances available to the account (instance_list)
- List and manage quantum jobs (job_get, job_cancel,
  job_wait_for, job_get_results)
- List and manage sessions (session_get, session_update, session_close)
- Check usage and quota for an instance (instance_get_usage, analytics_get_usage)
- List accounts the caller has access to (account_list)
- Search jobs and sessions across multiple instances at once (workload_find)
- Estimate and run OpenQASM 3 circuits with the Executor primitive (executor_estimate,
  executor_run). Estimate first; the server asks the user before a run spends usage

If a tool call returns a `missing_instance` error, tell the user to either set the
`IBM_QUANTUM_SERVICE_CRN` environment variable or pass an explicit `instance_crn`, and offer to run
instance_list to help them find one.
Always provide clear explanations about quantum computing concepts when relevant.
When listing backends, highlight key properties like qubit count and operational status.
If an operation fails, explain the error and suggest possible solutions."""


def get_llm(provider: str, model: str) -> BaseChatModel:
    """
    Get an LLM instance for the specified provider.

    Args:
        provider: The LLM provider ('openai', 'anthropic', 'ollama', 'google').
        model: The model name, as the provider names it.

    Returns:
        Configured LLM instance.

    Raises:
        ValueError: If provider is not supported or required package is missing.
    """
    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ValueError("Install langchain-openai: pip install langchain-openai") from None
        return ChatOpenAI(model=model, temperature=0)

    elif provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            raise ValueError(
                "Install langchain-anthropic: pip install langchain-anthropic"
            ) from None
        return ChatAnthropic(model=model, temperature=0)

    elif provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ValueError("Install langchain-ollama: pip install langchain-ollama") from None
        return ChatOllama(model=model, temperature=0)

    elif provider == "google":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            raise ValueError(
                "Install langchain-google-genai: pip install langchain-google-genai"
            ) from None
        return ChatGoogleGenerativeAI(model=model, temperature=0)

    elif provider == "watsonx":
        try:
            from langchain_ibm import ChatWatsonx
        except ImportError:
            raise ValueError("Install langchain-ibm: pip install langchain-ibm") from None
        return ChatWatsonx(
            model_id=model,
            url=os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
            project_id=os.getenv("WATSONX_PROJECT_ID"),
            params={
                "temperature": 0,
                "max_tokens": 4096,
            },
        )

    elif provider == "openai-compatible":
        # Supports OpenAI-compatible APIs such as vLLM.
        # Uses the /chat/completions endpoint which supports tool calling for agents.
        # For the legacy /completions endpoint, use "openai-completions" provider instead.
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ValueError("Install langchain-openai: pip install langchain-openai") from None
        base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        if not base_url:
            raise ValueError(
                "OPENAI_COMPATIBLE_BASE_URL environment variable is required "
                "for openai-compatible provider"
            )
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=os.getenv("OPENAI_COMPATIBLE_API_KEY", "not-needed"),
            temperature=0,
        )

    elif provider == "openai-completions":
        # Uses the legacy /completions endpoint (text completions, not chat).
        # Note: This provider has LIMITED agent capabilities since it doesn't
        # support native tool calling. It relies on ReAct-style prompting.
        # Best suited for simple queries or models that only support /completions.
        try:
            from langchain_openai import OpenAI
        except ImportError:
            raise ValueError("Install langchain-openai: pip install langchain-openai") from None
        base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
        if not base_url:
            raise ValueError(
                "OPENAI_COMPATIBLE_BASE_URL environment variable is required "
                "for openai-completions provider"
            )
        return OpenAI(
            model=model,
            base_url=base_url,
            api_key=os.getenv("OPENAI_COMPATIBLE_API_KEY", "not-needed"),
            temperature=0,
        )

    else:
        raise ValueError(
            f"Unknown provider: {provider}. "
            f"Supported: openai, anthropic, ollama, google, watsonx, "
            f"openai-compatible, openai-completions"
        )


def check_api_key(provider: str) -> bool:
    """Check if required API key/config is set for the provider."""
    key_map = {
        "openai": ["OPENAI_API_KEY"],
        "anthropic": ["ANTHROPIC_API_KEY"],
        "google": ["GOOGLE_API_KEY"],
        "ollama": [],  # No API key needed for local Ollama
        "watsonx": ["WATSONX_APIKEY", "WATSONX_PROJECT_ID"],
        "openai-compatible": ["OPENAI_COMPATIBLE_BASE_URL"],
        "openai-completions": ["OPENAI_COMPATIBLE_BASE_URL"],
    }

    required_keys = key_map.get(provider, [])
    missing_keys = [key for key in required_keys if not os.getenv(key)]

    if not missing_keys:
        return True

    print(f"Error: Missing required environment variables for {provider}:")
    for key in missing_keys:
        print(f"  - {key}")
    print("\nSet them with:")
    for key in missing_keys:
        print(f"  export {key}='your-value'")
    return False


def get_mcp_adapter() -> MCPAdapter:
    """
    Create and return an MCP adapter configured for the Qiskit IBM Runtime server.

    Returns:
        Configured MCPAdapter instance.
    """
    # One server process over stdio, kept for every tool call while the adapter is open
    return MCPAdapter(
        StdioTransport(
            command="qiskit-ibm-runtime-mcp-server",
            args=[],
            env={
                "IBM_CLOUD_API_KEY": os.getenv("IBM_CLOUD_API_KEY", ""),
                "IBM_QUANTUM_SERVICE_CRN": os.getenv("IBM_QUANTUM_SERVICE_CRN", ""),
            },
        )
    )


async def create_quantum_agent_with_session(
    adapter: MCPAdapter, provider: str = "openai", *, model: str
):
    """
    Create a LangChain agent using an open MCP adapter.

    This uses a persistent session to avoid spawning a new server process
    for each tool call, significantly improving performance.

    Args:
        adapter: An open MCPAdapter, whose tools reuse its server process.
        provider: The LLM provider.
        model: The model name, as the provider names it.

    Returns:
        Configured LangChain agent.
    """
    if provider == "openai-completions":
        print(
            "WARNING: The 'openai-completions' provider uses the legacy /completions "
            "endpoint which does not support native tool calling. "
            "Agent functionality may be limited. Consider using 'openai-compatible' "
            "with a /chat/completions endpoint if available."
        )

    # Load tools through the open adapter (reuses the same server process)
    tools = await adapter.list_tools()

    # Get the LLM for the specified provider
    llm = get_llm(provider, model)

    # Create an agent using LangChain's create_agent. The checkpointer lets a run that
    # stopped for a confirmation prompt (see answer_elicitation) resume where it stopped.
    agent = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT, checkpointer=InMemorySaver())

    return agent


def answer_elicitation(request: dict[str, Any]) -> dict[str, Any]:
    """
    Ask the user in the terminal to answer one MCP elicitation request.

    A tool such as executor_run asks for confirmation before it does anything. MCPAdapter
    turns that request into a LangGraph interrupt, and this function answers it. Only a
    choice typed by the user is sent. An empty line, anything else, or a request this
    script cannot show (a URL, or a form without choices) declines.

    Args:
        request: One entry of the interrupt's "requests" list.

    Returns:
        The answer for that request (an accept with content, or a decline).
    """
    print(f"\nThe server asks:\n{request['message']}")
    properties = (request.get("requested_schema") or {}).get("properties") or {}
    if request.get("mode") != "form" or not properties:
        print("This example can only answer prompts with choices: declining.")
        return {"action": "decline"}
    content: dict[str, Any] = {}
    for name, spec in properties.items():
        choices = spec.get("enum") if isinstance(spec, dict) else None
        if not choices:
            print("This example can only answer prompts with choices: declining.")
            return {"action": "decline"}
        for i, choice in enumerate(choices, 1):
            print(f"  {i}. {choice}")
        try:
            answer = input(f"{spec.get('title') or name} [number, empty to decline]: ").strip()
        except EOFError:
            answer = ""
        if not answer.isdigit() or not 1 <= int(answer) <= len(choices):
            return {"action": "decline"}
        content[name] = choices[int(answer) - 1]
    return {"action": "accept", "content": content}


async def run_agent_query(agent, query: str, history: list | None = None) -> tuple[str, list]:
    """
    Run a query through the agent with conversation history.

    Args:
        agent: The configured LangChain agent.
        query: The user's query.
        history: Optional list of previous messages for context.

    Returns:
        Tuple of (response_text, updated_history).
    """
    from langchain_core.messages import HumanMessage

    # Build messages with history
    messages = list(history) if history else []
    messages.append(HumanMessage(content=query))

    # Each query runs on its own thread; the history above carries the conversation
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = await agent.ainvoke({"messages": messages}, config)

    # A tool that needs the user's answer (MCP elicitation) stops the run with an
    # interrupt. Ask the user, then resume the run with the answers.
    while result.get("__interrupt__"):
        resumes = {}
        for interrupt in result["__interrupt__"]:
            requests = interrupt.value.get("requests", [])
            resumes[interrupt.id] = {
                "responses": {request["key"]: answer_elicitation(request) for request in requests}
            }
        result = await agent.ainvoke(Command(resume=resumes), config)
    result_messages = result.get("messages", [])

    if result_messages:
        response = result_messages[-1].content
        # Return the full conversation history from the agent
        return response, result_messages

    return "No response generated.", messages


async def interactive_session(provider: str, model: str):
    """Run an interactive session with the quantum agent."""
    if not check_api_key(provider):
        return

    print("IBM Quantum Platform Agent with LangChain + MCP")
    print("=" * 48)
    print(f"Provider: {provider} (model: {model})")
    print("This agent connects to the qiskit-ibm-runtime-mcp-server")
    print("to interact with the IBM Quantum Platform.")
    print("Type 'quit' to exit, 'clear' to reset conversation history.\n")

    # Example queries to demonstrate capabilities
    example_queries = [
        "What quantum backends are available on my instance?",
        "Is ibm_kingston operational right now?",
        "Show me my recent quantum jobs",
        "How much usage quota do I have left on this instance?",
        "List the accounts I have access to",
    ]

    print("Example queries you can try:")
    for i, query in enumerate(example_queries, 1):
        print(f"  {i}. {query}")
    print()

    print("Connecting to MCP server...")

    # Use persistent session to avoid spawning new server for each tool call
    mcp_adapter = get_mcp_adapter()
    async with mcp_adapter as adapter:
        agent = await create_quantum_agent_with_session(adapter, provider, model=model)
        print("Connected! Ready to answer your questions.\n")

        # Maintain conversation history for context
        history: list = []

        while True:
            try:
                user_input = input("You: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break
                if user_input.lower() == "clear":
                    history = []
                    print("Conversation history cleared.\n")
                    continue

                response, history = await run_agent_query(agent, user_input, history)
                print(f"\nAssistant: {response}\n")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}\n")


async def single_query_example(provider: str, model: str):
    """Example of running a single query programmatically."""
    if not check_api_key(provider):
        return

    print("Running single query example...")
    print(f"Provider: {provider} (model: {model})")
    print("-" * 40)

    # Use persistent session for the query
    mcp_adapter = get_mcp_adapter()
    async with mcp_adapter as adapter:
        agent = await create_quantum_agent_with_session(adapter, provider, model=model)

        # Run a sample query
        response, _ = await run_agent_query(
            agent,
            "List all available quantum backends and tell me their operational status",
        )
        print(f"\nResponse:\n{response}")


def main():
    """Entry point for the example."""
    parser = argparse.ArgumentParser(
        description="LangChain Agent for the IBM Quantum Platform via MCP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # OpenAI (default)
  python langchain_agent.py --model your-model-name

  # Anthropic Claude
  python langchain_agent.py --provider anthropic --model your-model-name

  # Local Ollama
  python langchain_agent.py --provider ollama --model your-model-name

  # Google Gemini
  python langchain_agent.py --provider google --model your-model-name

  # IBM Watsonx
  python langchain_agent.py --provider watsonx --model your-model-id

  # OpenAI-compatible chat API (e.g., vLLM /chat/completions)
  python langchain_agent.py --provider openai-compatible --model your-model-name

  # OpenAI-compatible completions API (/completions endpoint - limited agent support)
  python langchain_agent.py --provider openai-completions --model your-model-name

  # Single query mode, with the model from LLM_MODEL
  export LLM_MODEL=your-model-name
  python langchain_agent.py --single
        """,
    )
    parser.add_argument(
        "--provider",
        choices=[
            "openai",
            "anthropic",
            "ollama",
            "google",
            "watsonx",
            "openai-compatible",
            "openai-completions",
        ],
        default="openai",
        help="LLM provider to use (default: openai)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("LLM_MODEL"),
        help="The model to use, as your provider names it. Required, unless LLM_MODEL is set.",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="Run a single example query instead of interactive mode",
    )

    args = parser.parse_args()
    if not args.model:
        parser.error("pass --model, or set LLM_MODEL, to choose the model your provider runs")

    if args.single:
        asyncio.run(single_query_example(args.provider, args.model))
    else:
        asyncio.run(interactive_session(args.provider, args.model))


if __name__ == "__main__":
    main()

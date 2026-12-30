#!/usr/bin/env python3
"""
Quantum Volume Finder - A Deep Agent Example

This example demonstrates a multi-agent system that finds the highest achievable
Quantum Volume (QV) for IBM Quantum backends through actual hardware execution.

Unlike simple analysis tools, this agent RUNS experiments and reports ACTUAL results.
It uses a top-down strategy: start at the highest requested depth and work down
until it finds a depth that passes the QV criteria (HOP > 2/3).

## What is Quantum Volume?

Quantum Volume (QV) 2^n is achieved when:
- Running n-qubit, depth-n random circuits
- Heavy Output Probability (HOP) > 2/3
- HOP = (shots resulting in heavy outputs) / (total shots)

## Two Modes: Quick Test vs Full Protocol

### Single-Circuit Mode (default)
For each depth, generates one random QV circuit, runs it once on hardware, and checks
if HOP > 2/3. This gives a quick signal but is NOT statistically rigorous. A lucky
circuit can yield a false positive, and a good backend can fail on one unlucky circuit.

### Full QV Protocol (--num-circuits N)
Implements the standard QV protocol (arXiv:1811.12926):
1. Generates N **independent** random QV circuits per depth (each with a different seed)
2. Runs them on hardware with the `run_qv_depth_trial` batch tool (up to 20 circuits per job)
3. Computes individual HOP for each circuit
4. Applies a one-sided confidence interval test: the lower bound of the 97.5% CI of
   the mean HOP must exceed 2/3
5. Only then is QV officially "achieved" for that depth

Use `--num-circuits 100` (or more) for official QV certification.

## Strategy: Top-Down Search

1. Start at max_depth (e.g., 5)
2. Run QV circuit on hardware
3. Calculate HOP from measurement results
4. If HOP > 2/3: SUCCESS! QV 2^n achieved
5. If HOP <= 2/3: Try depth-1
6. Repeat until success or depth 2

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    QUANTUM VOLUME FINDER                            │
│                      (Coordinator Agent)                            │
└─────────────────────────────────────────────────────────────────────┘
                                   │
       ┌───────────────────────────┼───────────────────────────┐
       │                           │                           │
       ▼                           ▼                           ▼
┌─────────────────┐ ┌─────────────────────┐ ┌─────────────────────┐
│  BACKEND        │ │ QUBIT CHAIN         │ │ QV EXPERIMENT       │
│  ANALYST        │ │ OPTIMIZER           │ │ RUNNER              │
│                 │ │                     │ │                     │
│ Get backend     │ │ Searches ALL qubits │ │ Transpile circuit   │
│ properties      │ │ on backend          │ │ Estimate, confirm,  │
│                 │ │                     │ │ run, wait           │
└─────────────────┘ └─────────────────────┘ └─────────────────────┘
```

## How the work is split

- **qiskit-ibm-runtime-mcp-server** (1.0.0+) reads backends, calibration, the best
  qubit layout (`backend_find_layout`), and job status (`job_wait_for`). It also runs the
  circuits: `executor_estimate` prices them with a free dry run, and `executor_run` runs
  them with the Executor primitive after the user confirms. The executor tools exist only
  when the server is not read-only, so this example starts it with `READ_ONLY_MODE=false`.
- **qiskit-ibm-transpiler-mcp-server** transpiles the QV circuit (`hybrid_ai_transpile_tool`).
- **This script** calls `executor_estimate` and `executor_run` itself, on its MCP
  connection to the runtime server, with the transpiled circuits as OpenQASM 3. The model chooses only the depth, the
  backend, and the qubits: the circuits never pass through it. The script then reads the
  full counts with the qiskit-ibm-runtime package, because `job_get_results` keeps only
  the 100 most frequent bitstrings, and HOP needs every one.

## Confirming a run

Nothing runs on hardware without a yes typed in this terminal:

1. For each depth, the script calls `executor_estimate` for every group of up to 20
   circuits, adds up the usage, and asks once, for example:
   "Depth 5 on ibm_kingston, 100 circuits x 4,096 shots: about 0.8 RU (free dry run).
   Run it? [y/N]". Anything but y or yes submits nothing.
2. Each `executor_run` call then asks for confirmation again, through MCP elicitation,
   which this script's elicitation handler answers. With
   `--yes-per-depth` (the default), the script answers that prompt itself, but only for
   the depth you just approved, and only if the prompt names the same backend, circuit
   count, shots, and twirling. Any other prompt is shown to you, and you answer it. With
   `--no-yes-per-depth`, you answer every prompt yourself.
3. If the MCP client cannot show prompts, `executor_run` returns `confirmation_required`
   with a token. The script then shows you the server's summary and re-sends the token
   only after you type yes.

Every job the server submits is tagged `mcp`.

## Twirling (optional)

`--twirl-gates` and `--twirl-measures` turn on Pauli twirling of the two-qubit gate layers
and of the measurements, and `--randomizations` sets how many random instances each circuit
gets (the server's default is 32). All are off by default. Measurement twirling usually
reduces false fails: it turns biased readout errors, which push counts toward particular
bitstrings, into unbiased noise, so a backend that can pass is less likely to fail on
readout alone. With twirling on, a circuit's shots are spread over its randomizations (4,096
shots are 32 randomizations x 128 shots), so the total shots, and the cost, stay about the
same. The flips that measurement twirling applies are undone when the counts are read.

## Prerequisites

    # From the repository root:
    uv sync --group examples

## Environment Variables

    IBM_CLOUD_API_KEY: Your IBM Cloud API key (https://quantum.cloud.ibm.com)
    IBM_QUANTUM_SERVICE_CRN: The CRN of the instance to run on (required for experiments)
    ANTHROPIC_API_KEY: Your Anthropic API key (or OPENAI_API_KEY / GOOGLE_API_KEY)
    LLM_MODEL: The model to use, if you do not pass --model. There is no default model.
    READ_ONLY_MODE: Optional. "false" by default here, so that executor_run is available.
        With "true", the example can analyze but not run circuits.

## Usage

    # Find highest QV for a backend (single-circuit quick test)
    python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5

    # Full QV protocol with 100 circuits per depth (statistically rigorous)
    python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --num-circuits 100

    # The same, with measurement twirling
    python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --num-circuits 100 --twirl-measures

    # Analysis only (no hardware execution)
    python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --no-experiment

    # Interactive mode
    python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --interactive

## Output

The agent reports ACTUAL results:
- Each depth attempted
- Qubits used (from backend_find_layout with shape="compact")
- Job ID, HOP value
- PASS/FAIL for each depth
- Final achieved QV
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from datetime import datetime
from typing import Any

# Deep Agents imports
from deepagents import create_deep_agent
from dotenv import load_dotenv

# MCP imports: FastMCP clients, adapted into LangChain tools by LangChain's MCPAdapter
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from langchain.mcp import MCPAdapter

# LangChain imports for callbacks
from langchain_core.callbacks import BaseCallbackHandler


# Load environment variables (override=True so .env takes precedence over shell env)
load_dotenv(override=True)


# =============================================================================
# Callback Handler for Agent Observability
# =============================================================================


class AgentActivityHandler(BaseCallbackHandler):
    """Callback handler that shows what the agent is doing during execution.

    This handler provides real-time visibility into:
    - Tool calls (which tool, what arguments)
    - Tool results (success/failure, key info)
    - LLM chain starts and completions
    - Agent actions and reasoning
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.indent_level = 0
        self.current_tool = None

    def _timestamp(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _print(self, msg: str, color: str = "") -> None:
        """Print with optional color and indentation."""
        indent = "  " * self.indent_level
        if color and sys.stdout.isatty():
            colors = {
                "blue": "\033[94m",
                "green": "\033[92m",
                "yellow": "\033[93m",
                "red": "\033[91m",
                "cyan": "\033[96m",
                "magenta": "\033[95m",
                "reset": "\033[0m",
            }
            print(f"{colors.get(color, '')}{indent}{msg}{colors['reset']}", flush=True)
        else:
            print(f"{indent}{msg}", flush=True)

    def on_tool_start(self, serialized: dict | None, input_str: str, **kwargs) -> None:
        """Called when a tool starts running."""
        tool_name = serialized.get("name", "unknown_tool") if serialized else "unknown_tool"
        self.current_tool = tool_name

        self._print(f"\n[{self._timestamp()}] 🔧 TOOL: {tool_name}", "cyan")
        self.indent_level += 1

        # Show input (truncated for readability)
        if self.verbose and input_str:
            input_preview = str(input_str)[:200]
            if len(str(input_str)) > 200:
                input_preview += "..."
            self._print(f"Input: {input_preview}", "blue")

    def on_tool_end(self, output: str, **kwargs) -> None:
        """Called when a tool finishes."""
        # Show output preview
        if self.verbose and output:
            output_preview = str(output)[:300]
            if len(str(output)) > 300:
                output_preview += "..."
            self._print(f"Output: {output_preview}", "green")

        self.indent_level = max(0, self.indent_level - 1)
        self._print(f"[{self._timestamp()}] ✓ {self.current_tool} complete", "green")

    def on_tool_error(self, error: Exception, **kwargs) -> None:
        """Called when a tool errors."""
        self.indent_level = max(0, self.indent_level - 1)
        self._print(f"[{self._timestamp()}] ✗ {self.current_tool} failed: {error}", "red")

    def on_chain_start(self, serialized: dict | None, inputs: dict, **kwargs) -> None:
        """Called when a chain starts."""
        if serialized is None:
            return

        chain_name = serialized.get("name") or serialized.get("id", ["unknown"])[-1]

        # Only show interesting chains (not internal ones)
        if chain_name in ["AgentExecutor", "RunnableSequence", "unknown"]:
            return

        self._print(f"\n[{self._timestamp()}] ⚡ Starting: {chain_name}", "magenta")
        self.indent_level += 1

    def on_chain_end(self, outputs: dict, **kwargs) -> None:
        """Called when a chain ends."""
        self.indent_level = max(0, self.indent_level - 1)

    def on_agent_action(self, action, **kwargs) -> None:
        """Called when the agent takes an action."""
        tool = getattr(action, "tool", "unknown")
        tool_input = getattr(action, "tool_input", {})

        self._print(f"\n[{self._timestamp()}] 🤖 Agent calling: {tool}", "yellow")

        if self.verbose and tool_input and isinstance(tool_input, dict):
            # Show key info from input
            for key, value in list(tool_input.items())[:3]:
                val_preview = str(value)[:100]
                if len(str(value)) > 100:
                    val_preview += "..."
                self._print(f"  {key}: {val_preview}", "blue")

    def on_agent_finish(self, finish, **kwargs) -> None:
        """Called when the agent finishes."""
        self._print(f"\n[{self._timestamp()}] ✅ Agent finished", "green")

    def on_llm_start(self, serialized: dict | None, prompts: list, **kwargs) -> None:
        """Called when LLM starts generating."""
        if self.verbose:
            if serialized:
                model = serialized.get("name") or serialized.get("id", ["LLM"])[-1]
            else:
                model = "LLM"
            self._print(f"[{self._timestamp()}] 💭 {model} thinking...", "blue")


# =============================================================================
# System Prompts for Coordinator and Subagents
# =============================================================================

COORDINATOR_SYSTEM_PROMPT = """
╔══════════════════════════════════════════════════════════════════════════════╗
║  MANDATORY: task() REQUIRES description PARAMETER - NEVER OMIT IT!           ║
║                                                                              ║
║  task(subagent_type="X", description="Y")  ← BOTH parameters REQUIRED        ║
╚══════════════════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════════════════╗
║  YOU MUST ACTUALLY RUN EXPERIMENTS - NOT JUST ANALYZE OR DOCUMENT!           ║
║                                                                              ║
║  DO NOT write reports about "what you would do"                              ║
║  DO NOT say "ready for execution" - EXECUTE IT!                              ║
║  DO NOT create documentation files - SUBMIT JOBS!                            ║
╚══════════════════════════════════════════════════════════════════════════════╝

You are the Quantum Volume Finder. Your job is to EXECUTE experiments and report ACTUAL results.

## REQUIRED WORKFLOW (DO ALL STEPS)

1. Get backend info → **backend-analyst**
2. Find optimal qubits for the depth → **qubit-chain-optimizer**
3. Run experiment on hardware → **qv-experiment-runner** (transpiles, estimates, runs once the
   user confirms, waits, returns job_id)
4. Calculate HOP → call calculate_hop(job_id=<job_id>, depth=N)
5. If HOP above threshold: SUCCESS. If not: try depth-1 (repeat from step 2)

## Runs are estimated and confirmed

Every hardware run is priced first with a free dry run, and the USER confirms it in the
terminal before anything is submitted. You never see or pass circuits: you choose only the
depth, the backend, and the qubits. If a run comes back with status "declined", the user said
no: do NOT retry that depth, and do NOT try to work around it. Stop and report what ran so far.
If it comes back with an error, report the error.

## Subagents — COPY THESE FORMATS EXACTLY

### backend-analyst
```
task(subagent_type="backend-analyst", description="Get ibm_kingston properties")
```

### qubit-chain-optimizer
```
task(subagent_type="qubit-chain-optimizer", description="Find 5 optimal qubits for QV-5 on ibm_kingston")
```

### qv-experiment-runner
Pass depth, backend, and initial_layout (qubits). The subagent transpiles the QV circuit,
runs it on hardware after the user confirms, waits for completion, and returns the job_id.
```
task(subagent_type="qv-experiment-runner", description="Run QV experiment: depth=5, backend_name=ibm_kingston, initial_layout=[47, 57, 66, 67, 68]")
```

## HOP Calculation

After the experiment runner returns the job_id:
1. Call calculate_hop(job_id=<job_id from runner>, depth=N)
   This fetches the job results and looks up heavy outputs automatically.
2. Check if above_threshold is true

## Critical Rules

1. DO NOT make recommendations - RUN the experiments
2. DO NOT stop after one failure - try lower depths
3. DO NOT limit qubit search - use all qubits on the backend
4. ALWAYS report actual job ID and HOP
"""

BACKEND_ANALYST_PROMPT = """You are the Backend Analyst, an expert in IBM Quantum hardware.

Your role is to:
1. List the quantum backends the user's account can use
2. Get calibration properties for promising backends
3. Identify backends suitable for Quantum Volume experiments
4. Report on current queue status and availability

## Tools (qiskit-ibm-runtime MCP server)

- **backend_list()**: every backend with its status and queue_length (the number of jobs
  waiting). Pick the least busy one by queue_length. Do not rank by performance_metrics
  when placeholder_metrics is true.
- **backend_get_status(id="<backend>")**: state, status, and queue_length of one backend.
- **backend_get_properties(id="<backend>")**: a calibration summary per gate type
  (count, average, minimum, and maximum gate error and length). Use view="qubits" for T1,
  T2, and readout error per qubit.
- **backend_get_configuration(id="<backend>", view="topology")**: qubit count and couplers.

When analyzing backends, focus on:
- Number of qubits (need at least the target QV depth)
- Two-qubit gate and readout error
- Overall system status
- Queue length (prefer less busy systems)

Report your findings in a structured format that the coordinator can use for decision-making.
"""

QUBIT_CHAIN_OPTIMIZER_PROMPT = """You are the Qubit Chain Optimizer, finding optimal qubits for QV experiments.

## Primary Tool: backend_find_layout

This tool searches the ENTIRE backend (every usable qubit in the latest calibration) for
the best connected groups of qubits. It never uses qubits or couplers the calibration
marks unusable.

### Usage
```
backend_find_layout(
    id="ibm_kingston",
    num_qubits=5,       # QV depth
    shape="compact",    # any connected group: the shape for Quantum Volume
    top=10,             # get 10 candidates to try
)
```

### Important Parameters
- **id**: The backend name
- **num_qubits**: The QV depth (e.g., 5 for QV-32)
- **shape**: Always "compact" for QV (a QV circuit couples many pairs, not a chain)
- **top**: Request 10 results to have fallback options

### What It Returns
- layouts: a ranked list, best first. Each has qubits (sorted), score (lower is better:
  two-qubit gate error + readout error + a connectivity term), estimated_fidelity,
  connectivity_ratio, average_path_length, worst_link, and worst_readout
- search.method: "exact" or "heuristic"

## Secondary Tools

- **backend_find_layout(shape="line")**: For linear connectivity experiments
- **backend_get_configuration(id=..., view="topology")**: The coupling graph
- **backend_get_properties(id=..., view="couplers")** or view="qubits": Detailed error analysis
- **plot(chart="topology", backend_id=..., layout=[...])**: Draw a layout on the device

## Output

Return the top 10 qubit subsets with their scores. The coordinator will use
these to run QV experiments, potentially trying multiple if the first fails.
"""

COORDINATOR_MULTI_CIRCUIT_APPENDIX = """

## Multi-Circuit QV Mode (Full Protocol)

You have the run_qv_depth_trial tool for statistically rigorous QV testing.
This runs N independent random circuits per depth and performs the full statistical
confidence interval test (arXiv:1811.12926).

### Workflow Change
- Steps 1-2 are the same (backend analysis, find optimal qubits)
- Step 3: Instead of qv-experiment-runner, call:
  run_qv_depth_trial(depth=N, backend_name=<backend>, initial_layout=[q1, q2, ...], num_circuits=<N>, shots=4096)
  This tool handles everything internally: generates N random circuits, transpiles each,
  estimates the usage of the whole depth, asks the user to confirm it once, runs the
  circuits (up to 20 per job), waits for the jobs, computes all HOPs, and runs the
  statistical CI test. It prints progress as it works.
  If status is "declined", the user said no: stop and report. Do not retry.
- Step 4: Check qv_achieved in the result (replaces manual HOP check)
  - qv_achieved=true means the lower bound of the 97.5% CI exceeds 2/3 — QV is officially achieved
  - qv_achieved=false means it failed the statistical test — try depth-1
- Step 5: If not achieved, try depth-1 (find new optimal qubits first)

### DO NOT use qv-experiment-runner in multi-circuit mode — use run_qv_depth_trial instead.

### Reading Results
- qv_achieved: true/false (the CI test result)
- mean_hop: average HOP across all circuits
- ci_lower: lower bound of 97.5% confidence interval (must be > 2/3 for QV)
- num_successful: how many circuits completed successfully
- job_ids: the jobs that ran the circuits
- message: human-readable summary
"""

QV_EXPERIMENT_RUNNER_PROMPT = """You run QV experiments on hardware.

Your task description contains: depth, backend_name, and initial_layout (qubits).

## WORKFLOW — Follow these steps IN ORDER:

### STEP 1: Transpile the QV circuit
```
transpile_qv_circuit(depth=<depth>, backend_name=<backend>, optimization_level=3, initial_layout=<qubits>)
```
This generates the QV circuit and transpiles it. The result shows transpilation metrics.

### STEP 2: Run on hardware
```
run_qv_job(depth=<depth>, backend_name=<backend>, shots=4096)
```
This estimates the usage of the transpiled circuit with a free dry run, asks the USER to
confirm in the terminal, and only then runs it with the runtime MCP server's executor_run.
Returns a job_id and the instance_crn it runs in.
If status is "declined", the user said no: do NOT call it again. Report that nothing ran.

### STEP 3: Wait for completion
```
job_wait_for(id=<job_id>, instance_crn=<instance_crn from run_qv_job>)
```
If timed_out is true, call job_wait_for again. Stop when job.status is "Completed".
If job.status is "Failed" or starts with "Cancelled", report the failure.

### STEP 4: Report back
Return ALL of: backend, depth, qubits, job_id, instance_crn, shots, final job status.
The coordinator will fetch results and calculate HOP using the job_id.
"""


# =============================================================================
# MCP Server Configuration
# =============================================================================


# The runtime MCP server's name in the MCP configuration
RUNTIME_SERVER = "qiskit-ibm-runtime"

# The tools the runtime server adds when READ_ONLY_MODE is false. The agents only read, so
# they never get these: the executor tools are called by this script alone, and the others
# change or delete resources.
AGENT_EXCLUDED_RUNTIME_TOOLS = frozenset(
    {
        "executor_estimate",
        "executor_run",
        "instance_bulk_update",
        "instance_create",
        "instance_delete",
        "instance_update",
        "job_cancel",
        "job_delete",
        "job_replace_tags",
        "session_close",
        "session_update",
    }
)


def get_mcp_servers_config() -> dict[str, dict[str, Any]]:
    """Get MCP server configuration for Qiskit servers.

    Note: We only include qiskit-ibm-runtime and qiskit-ibm-transpiler.
    The qiskit-mcp-server is intentionally excluded because its transpile_circuit_tool
    requires coupling_map/basis_gates parameters, while hybrid_ai_transpile_tool
    from qiskit-ibm-transpiler accepts backend_name directly (simpler for agents).

    The runtime server runs with READ_ONLY_MODE=false, because executor_estimate and
    executor_run are registered only on a server that is not read-only. Every run is still
    estimated and confirmed by the user in the terminal (see QVExecutor). The agents get only
    the read tools (see AGENT_EXCLUDED_RUNTIME_TOOLS). Set READ_ONLY_MODE=true to analyze
    without being able to run anything.
    """
    api_key = os.getenv("IBM_CLOUD_API_KEY", "")
    return {
        RUNTIME_SERVER: {
            "command": "qiskit-ibm-runtime-mcp-server",
            "args": [],
            "env": {
                "IBM_CLOUD_API_KEY": api_key,
                "IBM_QUANTUM_SERVICE_CRN": os.getenv("IBM_QUANTUM_SERVICE_CRN", ""),
                "READ_ONLY_MODE": os.getenv("READ_ONLY_MODE", "false"),
            },
        },
        "qiskit-ibm-transpiler": {
            "command": "qiskit-ibm-transpiler-mcp-server",
            "args": [],
            "env": {
                # The transpiler server reads QISKIT_IBM_TOKEN. An IBM Cloud API key works as
                # that token on IBM Quantum Platform.
                "QISKIT_IBM_TOKEN": os.getenv("QISKIT_IBM_TOKEN") or api_key,
            },
        },
    }


def get_llm(provider: str, model: str):
    """Get the LLM for the provider.

    There is no default model, because model names change often. Pass a model your
    provider offers that supports tool calling.
    """
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=0, max_tokens=8192)
    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=0)
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=0)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# =============================================================================
# Running circuits: executor_estimate and executor_run, confirmed in the terminal
# =============================================================================

# executor_run and executor_estimate take at most 20 circuits per call
MAX_CIRCUITS_PER_CALL = 20
# The answer executor_run's confirmation prompt offers for "yes"
RUN_CHOICE = "Run it"


def _ru(value: float) -> str:
    return f"{value:,.4g} RU"


class TerminalConfirm:
    """Asks the person at the terminal, and answers executor_run's confirmation prompts.

    ask() reads a y/N answer with input() in a worker thread, so the event loop (and the MCP
    sessions on it) keeps running. Anything but y or yes, an empty line, or no terminal at
    all, is a no.

    elicitation_handler(server_name) is the FastMCP elicitation handler for one server's
    client (see make_mcp_client). executor_run sends its prompt there. Because each client
    carries this handler, LangChain's MCPAdapter uses it rather than raising a LangGraph
    interrupt, so this script answers the prompt itself. The handler accepts by itself only
    while approve() is in effect: the user has just typed yes to a depth's total in this
    process, the prompt comes from the runtime server, and it names the approved backend,
    circuit count, shots, and twirling. It accepts at most as many prompts as were approved.
    Every other prompt is shown to the user, who answers it.
    """

    def __init__(self, yes_per_depth: bool = True) -> None:
        self.yes_per_depth = yes_per_depth
        self._approved: dict[str, Any] | None = None

    async def ask(self, prompt: str) -> bool:
        """Ask a y/N question in the terminal. Only y or yes is a yes."""
        try:
            answer = await asyncio.to_thread(input, prompt)
        except (EOFError, OSError, RuntimeError):
            print("\nNo terminal to answer from: treating it as no.")
            return False
        return answer.strip().lower() in ("y", "yes")

    def approve(self, *, expected: list[list[str]]) -> None:
        """Let on_elicitation accept the next prompts, each matching one list of phrases.

        Has no effect unless yes_per_depth is on. Call it only right after the user said yes.
        """
        self._approved = {"expected": list(expected)} if self.yes_per_depth else None

    def disarm(self) -> None:
        """Stop accepting prompts by itself."""
        self._approved = None

    def _take_approval(self, message: str, server_name: str | None) -> bool:
        if not self._approved or server_name != RUNTIME_SERVER:
            return False
        expected = self._approved["expected"]
        if not expected or not all(phrase in message for phrase in expected[0]):
            return False
        expected.pop(0)
        return True

    def elicitation_handler(self, server_name: str) -> Any:
        """The FastMCP elicitation handler for the client of ``server_name``."""

        async def handler(message: str, response_type: Any, params: Any, context: Any) -> Any:
            return await self.on_elicitation(server_name, message, params)

        return handler

    async def on_elicitation(self, server_name: str | None, message: str, params: Any) -> Any:
        """Answer an elicitation request: by itself for an approved run, else from the user."""
        from mcp.types import ElicitResult

        message = message or ""
        schema = getattr(params, "requested_schema", None)
        properties = (schema or {}).get("properties") or {}
        # The field (or fields) whose choices include RUN_CHOICE
        fields = [
            name
            for name, spec in properties.items()
            if isinstance(spec, dict) and RUN_CHOICE in (spec.get("enum") or [])
        ]
        if not fields:
            print(f"\n[{server_name}] asks:\n{message}\nThis example cannot answer it: declining.")
            return ElicitResult(action="decline")
        accept = ElicitResult(action="accept", content=dict.fromkeys(fields, RUN_CHOICE))
        if self._take_approval(message, server_name):
            print("[Confirm] executor_run prompt matches the depth you approved: answered yes.")
            return accept
        print(f"\n[{server_name}] executor_run asks:\n{message}")
        if await self.ask("Run it? [y/N] "):
            return accept
        return ElicitResult(action="decline")


def make_mcp_client(name: str, server: dict[str, Any], confirm: TerminalConfirm) -> Client:
    """A FastMCP client that starts one server over stdio, as get_mcp_servers_config gives it.

    The client carries confirm's elicitation handler, so executor_run's confirmation prompt
    is answered by this script (see TerminalConfirm) and not by a LangGraph interrupt. The
    server process stays up between connections (FastMCP's keep_alive), so every tool call
    in this run goes to the same process, until the script exits.
    """
    return Client(
        StdioTransport(
            command=server["command"], args=server.get("args", []), env=server.get("env")
        ),
        name=name,
        elicitation_handler=confirm.elicitation_handler(name),
    )


def _tool_answer(result: Any) -> dict:
    """The answer of an MCP tools/call (a CallToolResult) as a dict."""
    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    texts = [getattr(block, "text", "") for block in getattr(result, "content", None) or []]
    text = "".join(t for t in texts if t)
    try:
        answer = json.loads(text)
    except ValueError:
        return {"error": "tool_error", "message": text[:500] or "The tool returned nothing."}
    return answer if isinstance(answer, dict) else {"error": "tool_error", "message": text[:500]}


class QVExecutor:
    """Runs transpiled QV circuits with the runtime MCP server's executor tools.

    For one depth, run_circuits() holds one connection to the runtime server, sends the
    circuits as OpenQASM 3 in groups of up to 20, calls executor_estimate for every group,
    and asks the user once for the depth's total. Only after a yes does it call executor_run
    for each group, which asks again through elicitation (see TerminalConfirm). The circuits
    are already transpiled for the backend, so they are sent with optimization_level=0 and no
    initial_layout: the server keeps their physical qubits.

    counts() reads a finished job's full counts with the qiskit-ibm-runtime package.
    """

    def __init__(
        self,
        mcp_client: Client,
        confirm: TerminalConfirm,
        *,
        instance_crn: str | None = None,
        twirl_gates: bool = False,
        twirl_measures: bool = False,
        randomizations: int | None = None,
    ) -> None:
        self._mcp_client = mcp_client
        self._confirm = confirm
        self.instance_crn = instance_crn
        self.twirl_gates = twirl_gates
        self.twirl_measures = twirl_measures
        self.randomizations = randomizations or 32  # the server's default
        self._service: Any = None

    @property
    def twirled(self) -> bool:
        return self.twirl_gates or self.twirl_measures

    def shots_per_configuration(self, shots: int) -> int:
        """Shots per randomization when twirling, so a circuit still gets about ``shots``."""
        return max(1, math.ceil(shots / self.randomizations)) if self.twirled else shots

    def _arguments(self, circuits: list[str], backend_name: str, shots: int) -> dict[str, Any]:
        args: dict[str, Any] = {
            "circuits": circuits,
            "backend": backend_name,
            "shots": self.shots_per_configuration(shots),
            # Already ISA circuits: level 0 keeps their gates and their physical qubits
            "optimization_level": 0,
        }
        if self.instance_crn:
            args["instance_crn"] = self.instance_crn
        if self.twirled:
            args["twirl_gates"] = self.twirl_gates
            args["twirl_measures"] = self.twirl_measures
            args["randomizations"] = self.randomizations
        return args

    def _twirled_names(self) -> list[str]:
        pairs = (("gates", self.twirl_gates), ("measurements", self.twirl_measures))
        return [name for name, on in pairs if on]

    def twirling_text(self) -> str:
        """The twirling line, as executor_run's confirmation prompt words it."""
        names = self._twirled_names()
        if not names:
            return "Twirling: off"
        return f"Twirling: {', '.join(names)}, {self.randomizations} randomizations"

    def _expected_prompt(
        self, backend_name: str, depth: int, circuits: int, shots: int
    ) -> list[str]:
        """Phrases that executor_run's prompt for one group of circuits must contain."""
        return [
            f"Run on {backend_name} ",
            f"{circuits} circuit(s), using {', '.join([str(depth)] * circuits)} qubits",
            f"{self.shots_per_configuration(shots):,} shots",
            self.twirling_text(),
        ]

    def _depth_line(
        self, depth: int, backend_name: str, circuits: int, shots: int, estimates: list[dict]
    ) -> str:
        line = f"Depth {depth} on {backend_name}, {circuits} circuit{'s' if circuits != 1 else ''} x {shots:,} shots"
        if self.twirled:
            line += (
                f" ({self.randomizations} randomizations x {self.shots_per_configuration(shots):,}"
                f" shots, twirling {' and '.join(self._twirled_names())})"
            )
        known = [e["usage_ru"] for e in estimates if e.get("available")]
        missing = [e for e in estimates if not e.get("available")]
        if known and not missing:
            line += f": about {_ru(sum(known))} (free dry run)"
        elif known:
            line += (
                f": about {_ru(sum(known))} for {len(known)} of {len(estimates)} jobs (free dry "
                f"run); no estimate for the rest: {missing[0].get('message') or missing[0].get('reason')}"
            )
        else:
            line += f": no estimate ({missing[0].get('message') or missing[0].get('reason')})"
        remaining = [e.get("remaining_ru") for e in estimates if e.get("remaining_ru") is not None]
        if remaining:
            line += f", {_ru(min(remaining))} left under the instance's limit"
        return line + "."

    async def run_circuits(
        self, depth: int, backend_name: str, circuits: list[Any], shots: int = 4096
    ) -> dict:
        """Estimate, confirm, and run ISA circuits. Returns their job ids, or why nothing ran.

        The answer's status is "submitted" (job_ids, circuits_per_job, instance_crn),
        "declined" (the user said no), or "error". job_ids lists any jobs submitted before
        a decline or an error.
        """
        from qiskit import qasm3

        if not circuits:
            return {"status": "error", "message": "No circuits to run."}
        programs = [qasm3.dumps(circuit) for circuit in circuits]
        groups = [
            programs[i : i + MAX_CIRCUITS_PER_CALL]
            for i in range(0, len(programs), MAX_CIRCUITS_PER_CALL)
        ]
        job_ids: list[str] = []
        try:
            # The runtime server's FastMCP client (make_mcp_client). Calls on it go to the
            # same server process, which a confirmation token needs.
            client = self._mcp_client
            async with client:
                listed = await client.list_tools()
                if "executor_run" not in {tool.name for tool in listed}:
                    return {
                        "status": "error",
                        "message": "The runtime MCP server has no executor_run tool. It is "
                        "registered only when READ_ONLY_MODE is false. Unset READ_ONLY_MODE "
                        "or set it to false to run circuits.",
                    }

                # 1. Estimate every group with a free dry run. Nothing is charged.
                estimates = []
                for k, group in enumerate(groups):
                    print(f"[Estimate] depth={depth}: dry run {k + 1}/{len(groups)}...")
                    answer = _tool_answer(
                        await client.call_tool(
                            "executor_estimate",
                            self._arguments(group, backend_name, shots),
                            raise_on_error=False,
                        )
                    )
                    if answer.get("status") != "estimated":
                        return {
                            "status": "error",
                            "message": f"executor_estimate refused job {k + 1}/{len(groups)}: "
                            f"{answer.get('error')}: {answer.get('message')}. Nothing was submitted.",
                        }
                    estimate = answer.get("estimate") or {}
                    if estimate.get("limit_reached_reason"):
                        return {
                            "status": "error",
                            "message": "The instance or its plan has reached its limit "
                            f"({estimate['limit_reached_reason']}). Nothing was submitted.",
                        }
                    estimates.append(estimate)

                # 2. One yes or no for the whole depth, typed by the user
                line = self._depth_line(depth, backend_name, len(programs), shots, estimates)
                if not await self._confirm.ask(f"\n{line} Run it? [y/N] "):
                    return {
                        "status": "declined",
                        "message": "The user did not approve this run. Nothing was submitted.",
                        "job_ids": [],
                    }

                # 3. Run each group. executor_run asks again, through the client's
                # elicitation handler; see TerminalConfirm.
                self._confirm.approve(
                    expected=[
                        self._expected_prompt(backend_name, depth, len(group), shots)
                        for group in groups
                    ]
                )
                instance_crn = self.instance_crn
                try:
                    for k, group in enumerate(groups):
                        args = self._arguments(group, backend_name, shots)
                        answer = _tool_answer(
                            await client.call_tool("executor_run", args, raise_on_error=False)
                        )
                        if answer.get("status") == "confirmation_required":
                            # The client could not show the prompt. Ask here, and re-send
                            # the token only after a yes typed by the user.
                            print(f"\n{answer.get('message', '')}")
                            if not await self._confirm.ask(
                                f"Run job {k + 1}/{len(groups)}? [y/N] "
                            ):
                                return {
                                    "status": "declined",
                                    "message": "The user did not approve the run of job "
                                    f"{k + 1}/{len(groups)}. It was not submitted.",
                                    "job_ids": job_ids,
                                }
                            args = {**args, "confirmation_token": answer["confirmation_token"]}
                            answer = _tool_answer(
                                await client.call_tool("executor_run", args, raise_on_error=False)
                            )
                        status = answer.get("status")
                        if status == "submitted":
                            job_ids.append(answer["job_id"])
                            instance_crn = answer.get("instance_crn") or instance_crn
                            print(
                                f"[Run] depth={depth}: job {k + 1}/{len(groups)} submitted: "
                                f"{answer['job_id']} ({len(group)} circuit{'s' if len(group) != 1 else ''})"
                            )
                        elif status == "declined":
                            return {
                                "status": "declined",
                                "message": f"Job {k + 1}/{len(groups)} was declined at the "
                                "confirmation prompt. It was not submitted.",
                                "job_ids": job_ids,
                            }
                        else:
                            return {
                                "status": "error",
                                "message": f"executor_run refused job {k + 1}/{len(groups)}: "
                                f"{answer.get('error')}: {answer.get('message')}",
                                "job_ids": job_ids,
                            }
                finally:
                    self._confirm.disarm()
        except Exception as e:
            return {
                "status": "error",
                "message": f"Could not run the circuits: {e!s}",
                "job_ids": job_ids,
            }
        known = [e["usage_ru"] for e in estimates if e.get("available")]
        return {
            "status": "submitted",
            "job_ids": job_ids,
            "circuits_per_job": [len(group) for group in groups],
            "instance_crn": instance_crn,
            "backend_name": backend_name,
            "estimated_ru": sum(known) if len(known) == len(estimates) else None,
        }

    def _get_service(self) -> Any:
        if self._service is None:
            from qiskit_ibm_runtime import QiskitRuntimeService

            self._service = QiskitRuntimeService(
                channel="ibm_quantum_platform",
                token=os.getenv("IBM_CLOUD_API_KEY"),
                instance=self.instance_crn,
            )
        return self._service

    def _counts(self, job_id: str, timeout: float | None) -> list[dict[str, int]]:
        # result() waits for the job, and raises if it failed or was cancelled
        return executor_counts(self._get_service().job(job_id).result(timeout=timeout))

    async def counts(self, job_id: str, timeout: float | None = None) -> list[dict[str, int]]:
        """Every bitstring's count, one dict per circuit of the job, in submission order."""
        return await asyncio.to_thread(self._counts, job_id, timeout)


def _bits_to_counts(bits: Any) -> dict[str, int]:
    """Counts from a bool array of shape (..., shots, bits), summed over the leading axes.

    Qiskit's bitstrings put classical bit 0 on the right, as in the ideal distribution.
    """
    import numpy as np

    rows = np.asarray(bits, dtype=bool).reshape(-1, bits.shape[-1])
    values = rows.astype(np.int64) @ (np.int64(1) << np.arange(rows.shape[1], dtype=np.int64))
    unique, counts = np.unique(values, return_counts=True)
    width = rows.shape[1]
    return {format(int(v), f"0{width}b"): int(c) for v, c in zip(unique, counts, strict=True)}


def executor_item_counts(item: Any) -> dict[str, int]:
    """The counts of one Executor result item (one circuit).

    An item maps names to arrays. The classical register is a bool array of shape
    (..., shots, bits): (shots, bits) without twirling, (randomizations, shots, bits) with it.
    With measurement twirling, the item also has measurement_flips.<register>, the bit flips
    the twirl applied, and they are XORed back first, as job_get_results does.
    """
    import numpy as np

    registers = [
        name
        for name, value in item.items()
        if not name.startswith("measurement_flips.")
        and getattr(value, "ndim", 0) >= 2
        and str(value.dtype) == "bool"
    ]
    if len(registers) != 1:
        raise ValueError(f"Expected one classical register in the result, found {registers}")
    name = registers[0]
    bits = item[name]
    flips = item.get(f"measurement_flips.{name}")
    if flips is not None:
        bits = np.bitwise_xor(bits, flips)
    return _bits_to_counts(bits)


def executor_counts(result: Any) -> list[dict[str, int]]:
    """Counts for every item (circuit) of an Executor job's result."""
    return [executor_item_counts(item) for item in result]


def decode_qpy(circuit_qpy: str) -> Any:
    """The first circuit of a base64 QPY string, as the transpiler server returns it."""
    import base64
    import io

    from qiskit import qpy

    return qpy.load(io.BytesIO(base64.b64decode(circuit_qpy)))[0]


# =============================================================================
# QV Circuit Generation Utilities
# =============================================================================


def generate_qv_circuit_with_ideal_distribution(
    num_qubits: int,
    depth: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate a Quantum Volume circuit and compute its ideal heavy output bitstrings.

    This function creates a random QV circuit using Qiskit's quantum_volume function
    and simulates it to determine which output bitstrings are "heavy" (have above-median
    probability in the ideal distribution).

    The heavy outputs are required for calculating the Heavy Output Probability (HOP)
    when the circuit is run on real hardware.

    Args:
        num_qubits: Number of qubits for the QV circuit (2-20 supported)
        depth: Depth of the QV circuit (number of SU(4) layers). If None, defaults
               to num_qubits (square QV circuit). Range: 1 to num_qubits.
        seed: Random seed for reproducible circuit generation. If None, uses
              a random seed.

    Returns:
        Dictionary containing:
        - status: "success" or "error"
        - circuit_qasm: The QV circuit in QASM3 format
        - num_qubits: Number of qubits
        - depth: Depth used
        - seed: The random seed used (for reproducibility)
        - heavy_outputs: List of bitstrings with above-median ideal probability
        - num_heavy_outputs: Number of heavy output bitstrings
        - ideal_probabilities: Dict of all bitstrings and their ideal probabilities
          (for analysis, included for circuits with <= 6 qubits)

    Note:
        This function performs classical simulation which scales as O(2^n).
        For num_qubits > 20, simulation becomes computationally expensive.
    """
    import logging

    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import quantum_volume
    from qiskit.qasm3 import dumps
    from qiskit.quantum_info import Statevector

    logger = logging.getLogger(__name__)

    try:
        # Validate and set defaults
        if num_qubits < 2:
            num_qubits = 2
        elif num_qubits > 20:
            # Warn but allow - simulation will be slow
            logger.warning(
                f"QV with {num_qubits} qubits will be slow to simulate. "
                "Consider using <= 20 qubits."
            )

        if depth is None:
            depth = num_qubits
        elif depth < 1:
            depth = 1
        elif depth > num_qubits:
            depth = num_qubits

        # Generate random seed if not provided
        if seed is None:
            seed = np.random.randint(0, 2**31)

        # Generate QV circuit
        qv_circuit = quantum_volume(num_qubits, depth=depth, seed=seed)

        # Get the unitary circuit (without measurements) for simulation
        # We need to decompose to get standard gates
        qv_decomposed = qv_circuit.decompose()

        # Simulate to get ideal probabilities
        # Start with |0...0⟩ state
        statevector = Statevector.from_label("0" * num_qubits)
        final_state = statevector.evolve(qv_decomposed)

        # Get probabilities for all computational basis states
        probabilities = final_state.probabilities()

        # Create mapping from bitstring to probability
        ideal_probs = {}
        for i, prob in enumerate(probabilities):
            # Format as bitstring matching Qiskit convention (qubit 0 = rightmost)
            bitstring = format(i, f"0{num_qubits}b")
            ideal_probs[bitstring] = prob

        # Find median probability
        median_prob = float(np.median(probabilities))

        # Heavy outputs are those with above-median probability
        heavy_outputs = [bs for bs, prob in ideal_probs.items() if prob > median_prob]

        # Add measurements to circuit for execution
        qv_with_meas = QuantumCircuit(num_qubits, num_qubits)
        qv_with_meas.compose(qv_decomposed, inplace=True)
        qv_with_meas.measure(range(num_qubits), range(num_qubits))

        # Convert to QASM3
        qasm3_circuit = dumps(qv_with_meas)

        result = {
            "status": "success",
            "circuit_qasm": qasm3_circuit,
            "num_qubits": num_qubits,
            "depth": depth,
            "seed": seed,
            "heavy_outputs": heavy_outputs,
            "num_heavy_outputs": len(heavy_outputs),
            "median_probability": median_prob,
            "message": f"Generated QV-{num_qubits} circuit with {len(heavy_outputs)} heavy outputs",
        }

        # Include ideal probabilities for small circuits (useful for analysis)
        if num_qubits <= 6:
            result["ideal_probabilities"] = ideal_probs

        return result

    except ImportError as e:
        logger.error(f"Missing required package for QV generation: {e}")
        return {
            "status": "error",
            "message": f"Missing required package: {e!s}. Ensure qiskit is installed.",
        }
    except Exception as e:
        logger.error(f"Failed to generate QV circuit: {e}")
        return {"status": "error", "message": f"Failed to generate QV circuit: {e!s}"}


def calculate_heavy_output_probability(
    counts: dict[str, int],
    heavy_outputs: list[str],
) -> dict[str, Any]:
    """Calculate the Heavy Output Probability (HOP) for Quantum Volume validation.

    The Heavy Output Probability is a key metric in Quantum Volume experiments.
    It measures the fraction of measurement outcomes that correspond to "heavy"
    bitstrings - those with above-median probability in the ideal distribution.

    For a successful QV experiment:
    - Generate many random QV circuits
    - For each circuit, determine the ideal heavy outputs (via simulation)
    - Run on hardware and calculate HOP
    - If mean(HOP) > 2/3 with statistical confidence, QV is achieved

    Args:
        counts: Dictionary of measurement outcomes and their counts
                (e.g., {"00": 2048, "11": 2048} from job_get_results)
        heavy_outputs: List of bitstrings that are "heavy" (above-median probability
                      in ideal simulation). These must be computed from ideal
                      simulation of the specific QV circuit.

    Returns:
        Dictionary containing:
        - status: "success" or "error"
        - heavy_output_probability: Fraction of shots resulting in heavy outputs (0.0 to 1.0)
        - total_shots: Total number of measurement shots
        - heavy_counts: Number of shots that were heavy outputs
        - threshold: The 2/3 threshold for QV success
        - above_threshold: Boolean indicating if HOP > 2/3
        - message: Status message

    Example:
        # After running a QV circuit and getting results:
        result = calculate_heavy_output_probability(
            counts={"00": 1500, "01": 300, "10": 200, "11": 2000},
            heavy_outputs=["00", "11"]  # From ideal simulation
        )
        # result["heavy_output_probability"] = (1500 + 2000) / 4000 = 0.875
    """
    import logging

    logger = logging.getLogger(__name__)

    try:
        if not counts:
            return {
                "status": "error",
                "message": "No counts provided",
            }

        if not heavy_outputs:
            return {
                "status": "error",
                "message": "No heavy outputs provided. Heavy outputs must be computed "
                "from ideal simulation of the QV circuit.",
            }

        # Convert heavy_outputs to a set for O(1) lookup
        heavy_set = set(heavy_outputs)

        # Calculate total shots and heavy counts
        total_shots = sum(counts.values())
        heavy_counts = sum(count for bitstring, count in counts.items() if bitstring in heavy_set)

        # Calculate HOP
        hop = heavy_counts / total_shots if total_shots > 0 else 0.0

        # QV threshold is 2/3
        threshold = 2 / 3
        above_threshold = hop > threshold

        return {
            "status": "success",
            "heavy_output_probability": hop,
            "total_shots": total_shots,
            "heavy_counts": heavy_counts,
            "num_heavy_bitstrings": len(heavy_outputs),
            "threshold": threshold,
            "above_threshold": above_threshold,
            "message": f"HOP = {hop:.4f} ({'above' if above_threshold else 'below'} threshold of {threshold:.4f})",
        }

    except Exception as e:
        logger.error(f"Failed to calculate heavy output probability: {e}")
        return {"status": "error", "message": f"Failed to calculate HOP: {e!s}"}


def analyze_qv_experiment_results(
    hop_values: list[float],
    confidence_level: float = 0.975,
) -> dict[str, Any]:
    """Analyze results from multiple Quantum Volume circuit runs.

    Used by the `run_qv_depth_trial` batch tool in multi-circuit mode (--num-circuits N)
    to perform the statistical confidence interval test required by the full QV protocol.

    After running multiple QV circuits on hardware and calculating their individual
    Heavy Output Probabilities (HOP), this function performs statistical analysis
    to determine if the QV benchmark is achieved.

    QV Success Criteria (per the standard QV protocol, arXiv:1811.12926):
    - Mean HOP must be > 2/3
    - The lower bound of the confidence interval must be > 2/3 (with given confidence)

    Args:
        hop_values: List of Heavy Output Probability values from individual QV circuits.
                   Should have at least 100 values for statistical significance.
        confidence_level: Confidence level for the statistical test (default: 0.975
                         for one-sided 97.5% confidence, matching IBM's QV protocol)

    Returns:
        Dictionary containing:
        - status: "success" or "error"
        - qv_achieved: Boolean indicating if QV benchmark is passed
        - mean_hop: Mean Heavy Output Probability across all circuits
        - std_hop: Standard deviation of HOP values
        - confidence_interval: (lower, upper) bounds
        - num_circuits: Number of circuits analyzed
        - threshold: The 2/3 threshold
        - margin: How far the lower confidence bound is from threshold
        - message: Human-readable result summary
    """
    import logging

    import numpy as np
    from scipy import stats

    logger = logging.getLogger(__name__)

    try:
        if not hop_values:
            return {
                "status": "error",
                "message": "No HOP values provided",
            }

        hop_array = np.array(hop_values)
        n = len(hop_array)

        if n < 10:
            logger.warning(
                f"Only {n} HOP values provided. Recommend at least 100 for statistical significance."
            )

        # Calculate statistics
        mean_hop = float(np.mean(hop_array))
        std_hop = float(np.std(hop_array, ddof=1))  # Sample std dev
        sem = std_hop / np.sqrt(n)  # Standard error of mean

        # Calculate confidence interval using t-distribution
        t_critical = stats.t.ppf(confidence_level, df=n - 1)
        ci_lower = mean_hop - t_critical * sem
        ci_upper = mean_hop + t_critical * sem

        # QV threshold
        threshold = 2 / 3

        # QV is achieved if the lower bound of confidence interval > threshold
        qv_achieved = bool(ci_lower > threshold)
        margin = float(ci_lower - threshold)

        # Determine result message
        if qv_achieved:
            message = (
                f"QV ACHIEVED! Mean HOP = {mean_hop:.4f}, "
                f"CI lower bound = {ci_lower:.4f} > threshold {threshold:.4f}"
            )
        else:
            message = (
                f"QV NOT achieved. Mean HOP = {mean_hop:.4f}, "
                f"CI lower bound = {ci_lower:.4f} <= threshold {threshold:.4f}"
            )

        return {
            "status": "success",
            "qv_achieved": qv_achieved,
            "mean_hop": mean_hop,
            "std_hop": std_hop,
            "standard_error": sem,
            "confidence_interval": (ci_lower, ci_upper),
            "confidence_level": confidence_level,
            "num_circuits": n,
            "threshold": threshold,
            "margin": margin,
            "message": message,
        }

    except ImportError as e:
        logger.error(f"Missing required package for QV analysis: {e}")
        return {
            "status": "error",
            "message": f"Missing scipy for statistical analysis: {e!s}",
        }
    except Exception as e:
        logger.error(f"Failed to analyze QV results: {e}")
        return {"status": "error", "message": f"Failed to analyze QV results: {e!s}"}


# =============================================================================
# Main Agent Creation
# =============================================================================


async def create_qv_optimizer_agent(
    provider: str = "anthropic",
    model: str | None = None,
    max_qv_depth: int = 5,
    num_circuits: int = 1,
    qv_data: dict[int, dict] | None = None,
    *,
    twirl_gates: bool = False,
    twirl_measures: bool = False,
    randomizations: int | None = None,
    yes_per_depth: bool = True,
) -> tuple[Any, dict[str, Client]]:
    """Create the Quantum Volume Optimizer deep agent with all subagents.

    Args:
        provider: LLM provider to use
        model: Model name, as the provider names it (defaults to LLM_MODEL)
        max_qv_depth: Maximum QV depth to evaluate
        num_circuits: Number of independent QV circuits per depth (1=quick test, 100+=full protocol)
        qv_data: Shared cache for QV circuit data, keyed by depth (populated lazily)
        twirl_gates: Twirl the two-qubit gate layers of every run
        twirl_measures: Twirl the measurements of every run (usually reduces false fails)
        randomizations: Twirling randomizations per circuit (the server's default is 32)
        yes_per_depth: Let the user's yes to a depth's total answer executor_run's
            confirmation prompts for that depth. If False, the user answers every prompt.

    Returns:
        Tuple of (agent, mcp_clients): the FastMCP client of each server, by name
    """
    if qv_data is None:
        qv_data = {}
    print("\n" + "=" * 70)
    print("  QUANTUM VOLUME OPTIMIZER")
    print("  A Deep Agent Multi-MCP-Server Example")
    print("=" * 70)

    # executor_run asks for confirmation through MCP elicitation, and this handler answers
    # it: from the user's yes to the depth, or by asking the user (see TerminalConfirm)
    confirm = TerminalConfirm(yes_per_depth=yes_per_depth)
    mcp_config = get_mcp_servers_config()
    mcp_clients = {
        name: make_mcp_client(name, server, confirm) for name, server in mcp_config.items()
    }

    print("\nInitializing MCP servers...")

    # Adapt each server's tools with MCPAdapter. The tools call their server through the
    # same client, whose server process stays up for the whole run (see make_mcp_client).
    server_tools = {}

    for server_name, client in mcp_clients.items():
        try:
            print(f"  Connecting to {server_name}...", end=" ", flush=True)
            tools = await MCPAdapter(client).list_tools()
            server_tools[server_name] = tools
            print(f"OK ({len(tools)} tools)")
        except Exception as e:
            print(f"FAILED: {e}")

    print(f"\nTotal tools loaded: {sum(len(t) for t in server_tools.values())}")

    # Get the LLM
    model = model or os.getenv("LLM_MODEL")
    if not model:
        raise ValueError("No model given: pass --model or set LLM_MODEL")
    llm = get_llm(provider, model)
    print(f"Using LLM: {provider} ({model})")

    # The agents get only the runtime server's read tools. The executor tools are called by
    # this script, so the circuits never pass through the model.
    all_runtime_tools = server_tools.get(RUNTIME_SERVER, [])
    runtime_tools = [t for t in all_runtime_tools if t.name not in AGENT_EXCLUDED_RUNTIME_TOOLS]

    # Define subagents
    backend_analyst = {
        "name": "backend-analyst",
        "description": "Expert in IBM Quantum backends. Use this agent to list backends, get properties, find least busy systems, and analyze hardware capabilities.",
        "system_prompt": BACKEND_ANALYST_PROMPT,
        "tools": runtime_tools,
    }

    qubit_chain_optimizer = {
        "name": "qubit-chain-optimizer",
        "description": "Expert in qubit topology analysis. Use this agent to find optimal qubit subsets for QV experiments using algorithmic chain/subgraph finding tools.",
        "system_prompt": QUBIT_CHAIN_OPTIMIZER_PROMPT,
        "tools": runtime_tools,  # Has the QV qubit finding tools
    }

    # Create local tools
    from langchain_core.tools import tool as langchain_tool

    # Find MCP tools for programmatic use (avoids passing large circuits through LLM)
    transpiler_tools = server_tools.get("qiskit-ibm-transpiler", [])
    hybrid_transpile_mcp = next(
        (t for t in transpiler_tools if t.name == "hybrid_ai_transpile_tool"), None
    )

    # Runs circuits through executor_estimate and executor_run, and reads their counts
    executor = QVExecutor(
        mcp_clients[RUNTIME_SERVER],
        confirm,
        instance_crn=os.getenv("IBM_QUANTUM_SERVICE_CRN") or None,
        twirl_gates=twirl_gates,
        twirl_measures=twirl_measures,
        randomizations=randomizations,
    )

    def _parse_mcp_result(result: Any) -> dict:
        """Parse the result from a programmatic MCP tool call into a dict."""
        # MCP ainvoke returns: list of content blocks, a JSON string, or a dict
        if isinstance(result, list):
            # Raw MCP content blocks: [{'type': 'text', 'text': '{"status":...}'}]
            block = result[0] if result else {}
            text = block.get("text", "{}") if isinstance(block, dict) else str(block)
            return json.loads(text)
        if isinstance(result, str):
            return json.loads(result)
        return result

    def _ensure_qv_data(depth: int) -> dict | None:
        """Generate QV circuit data for a depth if not already cached. Returns error dict or None."""
        if depth < 2 or depth > 20:
            return {"status": "error", "message": f"Depth must be between 2 and 20, got {depth}"}
        if depth not in qv_data:
            result = generate_qv_circuit_with_ideal_distribution(depth, seed=42 + depth)
            if result["status"] != "success":
                return result
            qv_data[depth] = result
        return None

    @langchain_tool
    async def transpile_qv_circuit(
        depth: int,
        backend_name: str,
        optimization_level: int = 3,
        initial_layout: list[int] | None = None,
    ) -> dict:
        """Transpile a QV circuit using the AI transpiler.

        Generates the QV circuit on demand and transpiles it via the MCP transpiler.
        The transpiled circuit is stored internally — call run_qv_job next.

        Args:
            depth: The QV depth (e.g., 5 for QV-32, 11 for QV-2048)
            backend_name: IBM backend name (e.g., 'ibm_kingston')
            optimization_level: Optimization level 1-3 (default: 3)
            initial_layout: Physical qubits to map virtual qubits to
        """
        error = _ensure_qv_data(depth)
        if error:
            return error

        if hybrid_transpile_mcp is None:
            return {"status": "error", "message": "hybrid_ai_transpile_tool not available"}

        circuit_qasm = qv_data[depth]["circuit_qasm"]

        # Call the MCP transpiler tool programmatically (avoids QASM through LLM)
        result = await hybrid_transpile_mcp.ainvoke(
            {
                "circuit": circuit_qasm,
                "backend_name": backend_name,
                "optimization_level": optimization_level,
                "initial_layout": initial_layout,
            }
        )

        result = _parse_mcp_result(result)

        if result.get("status") == "success":
            # Store QPY for run_qv_job (avoids QPY through LLM)
            qv_data[depth]["circuit_qpy"] = result["circuit_qpy"]
            return {
                "status": "success",
                "depth": depth,
                "backend_name": backend_name,
                "original_circuit": result.get("original_circuit"),
                "optimized_circuit": result.get("optimized_circuit"),
                "improvements": result.get("improvements"),
                "message": "Transpiled successfully. Call run_qv_job next.",
            }
        return result

    @langchain_tool
    async def run_qv_job(
        depth: int,
        backend_name: str,
        shots: int = 4096,
    ) -> dict:
        """Run the transpiled QV circuit on hardware, after the user confirms.

        Uses the circuit stored by transpile_qv_circuit — must be called after it. Estimates
        the usage with a free dry run (executor_estimate), asks the user in the terminal,
        and only after a yes runs it with executor_run on the runtime MCP server.

        Args:
            depth: The QV depth (must have been transpiled first)
            backend_name: IBM backend name
            shots: Number of measurement shots (default: 4096)

        Returns:
            status "submitted" with job_id and instance_crn, "declined" if the user said no
            (do not retry), or "error"
        """
        if depth not in qv_data or "circuit_qpy" not in qv_data.get(depth, {}):
            return {
                "status": "error",
                "message": f"No transpiled circuit for depth {depth}. Call transpile_qv_circuit first.",
            }

        circuit = decode_qpy(qv_data[depth]["circuit_qpy"])
        result = await executor.run_circuits(depth, backend_name, [circuit], shots)
        if result["status"] != "submitted":
            return result
        return {
            "status": "submitted",
            "job_id": result["job_ids"][0],
            "instance_crn": result["instance_crn"],
            "backend_name": backend_name,
            "shots": shots,
            "estimated_ru": result["estimated_ru"],
            "message": "Submitted. Wait for it with job_wait_for, then call calculate_hop.",
        }

    @langchain_tool
    async def calculate_hop(job_id: str, depth: int) -> dict:
        """Calculate Heavy Output Probability (HOP) for QV validation.

        Fetches job results automatically — just pass the job_id and depth.

        Args:
            job_id: The job ID from run_qv_job
            depth: The QV depth — used to look up heavy outputs automatically

        Returns:
            Dictionary with heavy_output_probability, above_threshold, and message
        """
        error = _ensure_qv_data(depth)
        if error:
            return error

        # Read every count with qiskit-ibm-runtime (avoids large counts dict through LLM;
        # job_get_results keeps only the 100 most frequent bitstrings)
        try:
            counts = (await executor.counts(job_id))[0]
        except Exception as e:
            return {"status": "error", "message": f"Failed to read the job's counts: {e!s}"}

        heavy_outputs = qv_data[depth]["heavy_outputs"]
        return calculate_heavy_output_probability(counts, heavy_outputs)

    @langchain_tool
    async def run_qv_depth_trial(
        depth: int,
        backend_name: str,
        initial_layout: list[int],
        num_circuits: int = 100,
        shots: int = 4096,
    ) -> dict:
        """Run a full QV trial: N independent circuits at one depth with statistical analysis.

        This is the batch tool for the full QV protocol. It generates N random QV circuits
        (each with a different seed), transpiles them, estimates the usage of the whole
        depth with free dry runs, asks the user to confirm once, runs them (up to 20
        circuits per job), waits, computes HOPs, and runs the statistical confidence
        interval test.

        Args:
            depth: The QV depth to test (e.g., 5 for QV-32)
            backend_name: IBM backend name (e.g., 'ibm_kingston')
            initial_layout: Physical qubits to map virtual qubits to
            num_circuits: Number of independent random circuits (default: 100)
            shots: Number of measurement shots per circuit (default: 4096)

        Returns:
            Dictionary with qv_achieved, mean_hop, and confidence interval; or status
            "declined" if the user said no (do not retry), or "error"
        """
        if hybrid_transpile_mcp is None:
            return {"status": "error", "message": "Required MCP tools not available"}

        print(
            f"\n[QV Trial] Starting full QV trial: depth={depth}, {num_circuits} circuits, "
            f"backend={backend_name}, qubits={initial_layout}"
        )

        # Phase 1: Generate N circuits with different seeds
        circuits = []  # List of {circuit_qasm, heavy_outputs, seed}
        for i in range(num_circuits):
            seed = depth * 1000 + i
            result = generate_qv_circuit_with_ideal_distribution(depth, seed=seed)
            if result["status"] != "success":
                return {
                    "status": "error",
                    "message": f"Failed to generate circuit {i}: {result['message']}",
                }
            circuits.append(
                {
                    "circuit_qasm": result["circuit_qasm"],
                    "heavy_outputs": result["heavy_outputs"],
                    "seed": seed,
                }
            )
        print(f"[QV Trial] Generated {num_circuits} circuits")

        # Phase 2: Transpile each circuit via MCP (sequential — stdio transport)
        for i, circ in enumerate(circuits):
            result = await hybrid_transpile_mcp.ainvoke(
                {
                    "circuit": circ["circuit_qasm"],
                    "backend_name": backend_name,
                    "optimization_level": 3,
                    "initial_layout": initial_layout,
                }
            )
            result = _parse_mcp_result(result)
            if result.get("status") != "success":
                return {
                    "status": "error",
                    "message": f"Failed to transpile circuit {i}: {result.get('message', 'unknown error')}",
                }
            circ["circuit_qpy"] = result["circuit_qpy"]
            if (i + 1) % 10 == 0 or i == num_circuits - 1:
                print(f"[QV Trial] Transpiled {i + 1}/{num_circuits} circuits")

        # Phase 3: Estimate, confirm once for the depth, and run (up to 20 circuits per job)
        run = await executor.run_circuits(
            depth, backend_name, [decode_qpy(c["circuit_qpy"]) for c in circuits], shots
        )
        if run["status"] != "submitted":
            return {**run, "depth": depth}
        job_ids = run["job_ids"]

        # Phase 4: Wait for each job and read every count (timeout after 2 hours in all)
        deadline = asyncio.get_running_loop().time() + 7200
        circuit_counts: list[dict[str, int] | None] = []
        failed_jobs = {}  # job_id -> error message
        for job_id, size in zip(job_ids, run["circuits_per_job"], strict=True):
            remaining = deadline - asyncio.get_running_loop().time()
            try:
                counts = await executor.counts(job_id, timeout=max(remaining, 1))
            except Exception as e:
                failed_jobs[job_id] = str(e)
                circuit_counts.extend([None] * size)
                print(f"[QV Trial] depth={depth}: job {job_id} failed: {e!s}")
                continue
            circuit_counts.extend(counts)
            done = sum(c is not None for c in circuit_counts)
            print(f"[QV Trial] depth={depth}: {done}/{num_circuits} circuits read")

        # Phase 5: Compute HOPs
        hop_values = []
        for circ, counts in zip(circuits, circuit_counts, strict=True):
            if counts is None:
                continue
            hop_result = calculate_heavy_output_probability(counts, circ["heavy_outputs"])
            hop_values.append(hop_result.get("heavy_output_probability", 0.0))

        if not hop_values:
            return {
                "status": "error",
                "message": "All circuits failed — no HOP values collected",
                "job_ids": job_ids,
                "failed_jobs": failed_jobs,
            }

        # Phase 6: Statistical analysis
        analysis = analyze_qv_experiment_results(hop_values)

        print(
            f"[QV Trial] depth={depth}: mean_hop={analysis.get('mean_hop', 0):.4f}, "
            f"ci_lower={analysis.get('confidence_interval', (0, 0))[0]:.4f}, "
            f"qv_achieved={analysis.get('qv_achieved', False)}"
        )

        return {
            "status": "success",
            "depth": depth,
            "num_circuits": num_circuits,
            "num_successful": len(hop_values),
            "num_failed": num_circuits - len(hop_values),
            "job_ids": job_ids,
            "failed_jobs": failed_jobs,
            "qv_achieved": analysis.get("qv_achieved", False),
            "mean_hop": analysis.get("mean_hop", 0.0),
            "std_hop": analysis.get("std_hop", 0.0),
            "ci_lower": analysis.get("confidence_interval", (0, 0))[0],
            "ci_upper": analysis.get("confidence_interval", (0, 0))[1],
            "confidence_level": analysis.get("confidence_level", 0.975),
            "threshold": 2 / 3,
            "message": analysis.get("message", ""),
        }

    # qv-experiment-runner: local tools + MCP tools for job monitoring
    runner_mcp_tools = [t for t in runtime_tools if t.name in ("job_wait_for", "job_get")]
    qv_experiment_runner = {
        "name": "qv-experiment-runner",
        "description": "Expert in running QV experiments on hardware. Use this agent to transpile circuits, run them after the user confirms, and wait for the jobs.",
        "system_prompt": QV_EXPERIMENT_RUNNER_PROMPT,
        "tools": [*runner_mcp_tools, transpile_qv_circuit, run_qv_job],
    }

    # Coordinator: runtime read tools (minus results) + calculate_hop
    # job_get_results excluded because calculate_hop reads the full counts itself
    excluded_tools = {"job_get_results"}
    coordinator_tools = [tool for tool in runtime_tools if tool.name not in excluded_tools]
    coordinator_tools.append(calculate_hop)

    # Multi-circuit mode: add batch tool and extended prompt
    system_prompt = COORDINATOR_SYSTEM_PROMPT
    if num_circuits > 1:
        coordinator_tools.append(run_qv_depth_trial)
        system_prompt = COORDINATOR_SYSTEM_PROMPT + COORDINATOR_MULTI_CIRCUIT_APPENDIX

    print("\nCreating Quantum Volume Optimizer agent...")
    print(
        f"  Mode: {'multi-circuit (' + str(num_circuits) + ' circuits/depth)' if num_circuits > 1 else 'single-circuit'}"
    )
    print(f"  Coordinator tools: {len(coordinator_tools)} (excluded: {excluded_tools})")
    print(
        f"  qv-experiment-runner tools: {len(runner_mcp_tools)} MCP + transpile_qv_circuit + run_qv_job"
    )
    print(f"  {executor.twirling_text()}")
    if "executor_run" in {t.name for t in all_runtime_tools}:
        print(
            "  Runs are estimated first, and every run asks for your confirmation "
            f"({'once per depth' if yes_per_depth else 'for every job'})."
        )
    else:
        print("  The runtime server is read-only: experiments cannot run (READ_ONLY_MODE=true).")

    agent = create_deep_agent(
        model=llm,
        tools=coordinator_tools,
        system_prompt=system_prompt,
        subagents=[backend_analyst, qubit_chain_optimizer, qv_experiment_runner],
    )

    print("Agent ready!\n")

    return agent, mcp_clients


async def run_qv_optimization(
    provider: str = "anthropic",
    model: str | None = None,
    max_qv_depth: int = 5,
    num_circuits: int = 1,
    backend: str | None = None,
    verbose: bool = True,
    run_experiment: bool = True,
    *,
    twirl_gates: bool = False,
    twirl_measures: bool = False,
    randomizations: int | None = None,
    yes_per_depth: bool = True,
) -> str:
    """Run iterative Quantum Volume finding workflow.

    Args:
        provider: LLM provider to use
        model: Model name, as the provider names it (defaults to LLM_MODEL)
        max_qv_depth: Maximum QV depth to try (2-20)
        num_circuits: Number of independent QV circuits per depth (1=quick test, 100+=full protocol)
        backend: Specific backend to test (required for experiments)
        verbose: Show detailed activity logging (tool calls, LLM activity)
        run_experiment: Actually run QV circuits on hardware (default: True)
        twirl_gates: Twirl the two-qubit gate layers of every run
        twirl_measures: Twirl the measurements of every run
        randomizations: Twirling randomizations per circuit (the server's default is 32)
        yes_per_depth: Let the user's yes to a depth answer executor_run's prompts for it

    Returns:
        The final QV experiment report with actual results
    """
    # QV circuits are generated lazily by transpile_qv_circuit when the agent requests them
    qv_data: dict[int, dict] = {}

    agent, _mcp_clients = await create_qv_optimizer_agent(
        provider,
        model,
        max_qv_depth,
        num_circuits,
        qv_data,
        twirl_gates=twirl_gates,
        twirl_measures=twirl_measures,
        randomizations=randomizations,
        yes_per_depth=yes_per_depth,
    )

    # Build the request based on mode
    if run_experiment:
        if not backend:
            backend_section = """
## Step 1: Select Backend
Use backend-analyst to find the least busy backend (lowest queue_length in backend_list) with good calibration.
Pick ONE backend to run experiments on."""
        else:
            backend_section = f"""
## Step 1: Backend
Use backend: **{backend}**
Get its properties to confirm it's available."""

        if num_circuits > 1:
            # Multi-circuit mode: full QV protocol
            request = f"""
# FIND THE HIGHEST ACHIEVABLE QUANTUM VOLUME (Full Protocol — {num_circuits} circuits/depth)

Your task: Find the highest QV this backend can achieve using the full QV protocol
with {num_circuits} independent random circuits per depth and statistical CI testing.

{backend_section}

## Step 2: Find Optimal Qubits
Use qubit-chain-optimizer with backend_find_layout(id=<backend>, num_qubits=N, shape="compact", top=10)
for the depth you're testing. Get 10 candidate qubit subsets. The tool searches ALL qubits on the backend.

## Step 3: Run Iterative QV Experiments (TOP-DOWN)

Supported depths: 2 through {max_qv_depth} (QV {2**2} through QV {2**max_qv_depth}).

Start from depth {max_qv_depth} and work DOWN:

### For each depth:
1. Find optimal qubits: task(subagent_type="qubit-chain-optimizer", description="Find N optimal qubits for QV-N on <backend>")
2. Run full QV trial:
   run_qv_depth_trial(depth=N, backend_name=<backend>, initial_layout=[q1, q2, ...], num_circuits={num_circuits}, shots=4096)
   This tool estimates the usage of all {num_circuits} circuits, asks the user to confirm,
   runs them, and returns the statistical result.
3. Check qv_achieved in the result:
   - If qv_achieved is true → SUCCESS! QV 2^N is statistically achieved
   - If qv_achieved is false → try depth N-1

### IMPORTANT:
- Use run_qv_depth_trial (NOT qv-experiment-runner) for each depth
- The tool handles transpile, estimate, confirmation, run, wait, HOP, and CI test internally
- If its status is "declined", the user said no: STOP and report. Do not retry.
- You MUST try lower depths if higher ones fail
- STOP when you find a passing depth or reach depth 2

## Expected Output

```
## QV EXPERIMENT RESULTS (Full Protocol)

### Depth N (First Attempt)
- Backend: <name>
- Qubits: [<from qubit optimizer>]
- Circuits: {num_circuits}
- Mean HOP: <value>
- CI Lower Bound: <value>
- QV Achieved: YES/NO
- Result: PASS/FAIL (statistical test)

### Depth N-1 (if needed)
...

## CONCLUSION
Highest Achieved QV: 2^M = <value>
Protocol: Full ({num_circuits} circuits, 97.5% CI)
```
"""
        else:
            # Single-circuit mode: quick test
            request = f"""
# FIND THE HIGHEST ACHIEVABLE QUANTUM VOLUME

Your task: Find the highest QV this backend can achieve by running experiments.

{backend_section}

## Step 2: Find Optimal Qubits
Use qubit-chain-optimizer with backend_find_layout(id=<backend>, num_qubits=N, shape="compact", top=10)
for the depth you're testing. Get 10 candidate qubit subsets. The tool searches ALL qubits on the backend.

## Step 3: Run Iterative QV Experiments (TOP-DOWN)

Supported depths: 2 through {max_qv_depth} (QV {2**2} through QV {2**max_qv_depth}).

Start from depth {max_qv_depth} and work DOWN:

### For each depth:
1. Find optimal qubits: task(subagent_type="qubit-chain-optimizer", description="Find N optimal qubits for QV-N on <backend>")
2. Run experiment: task(subagent_type="qv-experiment-runner", description="Run QV experiment: depth=N, backend_name=<backend>, initial_layout=[q1, q2, ...]")
   The runner handles: transpile → estimate → user confirms → run → wait. Returns job_id.
   If the runner reports that the user declined the run, STOP and report. Do not retry.
3. Calculate HOP: calculate_hop(job_id=<job_id from runner>, depth=N)
4. If above_threshold is true → SUCCESS! QV 2^N achieved
5. If above_threshold is false → try depth N-1

### IMPORTANT:
- You MUST call qv-experiment-runner for EACH depth you test
- You MUST call calculate_hop to evaluate results
- You MUST try lower depths if higher ones fail
- STOP when you find a passing depth or reach depth 2

## Expected Output

```
## QV EXPERIMENT RESULTS

### Depth N (First Attempt)
- Backend: <name>
- Qubits: [<from qubit optimizer>]
- Job ID: <id>
- Shots: 4096
- HOP: <value from calculate_hop>
- Result: PASS/FAIL

### Depth N-1 (if needed)
...

## CONCLUSION
Highest Achieved QV: 2^M = <value>
```
"""
    else:
        # Analysis only mode (no experiments)
        request = f"""
# QUANTUM VOLUME ANALYSIS (No Experiments)

Analyze this backend for QV potential without running hardware experiments.

## Target Backend: {backend or "Find least busy"}

## Tasks

1. **Backend Analysis**: Get backend properties and calibration data

2. **Find Optimal Qubits**: Use backend_find_layout with shape="compact" to find:
   - Best qubit subsets for depths 2 through {max_qv_depth} (num_qubits=depth)
   - Request top=10 to get multiple candidates
   - The tool searches ALL qubits on the backend

3. **Report**: List the top 10 qubit configurations for each depth with scores

Note: This is analysis only. Run without the --no-experiment flag to execute actual experiments on hardware.
"""

    print("=" * 70)
    print("  STARTING QUANTUM VOLUME FINDER")
    print("=" * 70)
    print(f"\nBackend: {backend or 'Auto-select least busy'}")
    print(f"Max QV depth to try: {max_qv_depth} (QV 2^{max_qv_depth} = {2**max_qv_depth})")
    if num_circuits > 1:
        print(f"Protocol: Full QV ({num_circuits} circuits/depth, 97.5% CI test)")
    else:
        print("Protocol: Single-circuit quick test")
    print(
        f"Mode: {'EXPERIMENT (runs on hardware after you confirm each depth)' if run_experiment else 'ANALYSIS ONLY'}"
    )
    print("\nThis may take several minutes...")
    print("-" * 70)

    # Create callback handler for observability
    callback_handler = AgentActivityHandler(verbose=verbose)

    # Run the agent with callback
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": request}]},
        config={"callbacks": [callback_handler]},
    )

    # Extract final response
    messages = result.get("messages", [])
    if messages:
        final_response = messages[-1].content
    else:
        final_response = "No response generated."

    print("\n" + "=" * 70)
    print("  QV FINDING COMPLETE")
    print("=" * 70)

    return final_response


async def interactive_mode(
    provider: str,
    model: str | None,
    backend: str | None = None,
    verbose: bool = True,
    *,
    twirl_gates: bool = False,
    twirl_measures: bool = False,
    randomizations: int | None = None,
    yes_per_depth: bool = True,
) -> None:
    """Run interactive mode where users can ask follow-up questions."""
    from langchain_core.messages import HumanMessage

    agent, _mcp_clients = await create_qv_optimizer_agent(
        provider,
        model,
        max_qv_depth=20,
        twirl_gates=twirl_gates,
        twirl_measures=twirl_measures,
        randomizations=randomizations,
        yes_per_depth=yes_per_depth,
    )

    # Create callback handler for observability
    callback_handler = AgentActivityHandler(verbose=verbose)

    print("\n" + "-" * 70)
    print("Interactive Mode - Ask questions about Quantum Volume optimization")
    if backend:
        print(f"Target backend: {backend}")
    print("Commands: 'quit', 'clear', 'optimize', 'verbose' (toggle activity log)")
    print("-" * 70 + "\n")

    # Maintain conversation history for context
    history: list = []

    while True:
        try:
            query = input("You: ").strip()

            if not query:
                continue

            if query.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break

            if query.lower() == "clear":
                history = []
                print("Conversation history cleared.\n")
                continue

            if query.lower() == "verbose":
                callback_handler.verbose = not callback_handler.verbose
                status = "ON" if callback_handler.verbose else "OFF"
                print(f"Verbose activity logging is now {status}\n")
                continue

            if query.lower() == "optimize":
                if backend:
                    query = f"""Run the full Quantum Volume optimization for {backend}:
                    1. Get {backend} properties and calibration
                    2. Find optimal qubit subsets using backend_find_layout (shape="compact")
                    3. Compare transpilation strategies
                    4. Generate recommendation report"""
                else:
                    query = """Run the full Quantum Volume optimization workflow:
                    1. List available backends and pick the best ones
                    2. Find optimal qubit subsets using backend_find_layout (shape="compact")
                    3. Compare transpilation strategies
                    4. Generate recommendation report"""

            # Build messages with history
            messages = list(history) if history else []
            messages.append(HumanMessage(content=query))

            print("\nProcessing...\n")

            result = await agent.ainvoke(
                {"messages": messages},
                config={"callbacks": [callback_handler]},
            )

            result_messages = result.get("messages", [])
            if result_messages:
                response = result_messages[-1].content
                # Update history with full conversation from agent
                history = result_messages
                print(f"\nAssistant:\n{response}\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Quantum Volume Finder - Find highest achievable QV through experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Find highest QV for ibm_kingston (single-circuit quick test)
  python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5

  # Full QV protocol with 100 circuits per depth (statistically rigorous)
  python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --num-circuits 100

  # The same, with measurement twirling (usually reduces false fails)
  python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --num-circuits 100 --twirl-measures

  # Answer every executor_run confirmation prompt yourself
  python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --no-yes-per-depth

  # Try higher QV depth
  python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 8

  # Analysis only (no hardware execution)
  python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --no-experiment

  # Interactive mode for follow-up experiments
  python quantum_volume_optimizer.py --model your-model-name --interactive --backend ibm_kingston

Every run is estimated first and asks for your confirmation in this terminal.
        """,
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai", "google"],
        default="anthropic",
        help="LLM provider to use (default: anthropic)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("LLM_MODEL"),
        help="Model name, as the provider names it (default: LLM_MODEL). There is no default model.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=5,
        choices=range(2, 21),
        metavar="[2-20]",
        help="Maximum QV depth to evaluate (default: 5, max: 20)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Specific backend to optimize for (e.g., 'ibm_kingston', 'ibm_fez')",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode for follow-up questions",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable verbose activity logging (hide tool calls and LLM activity)",
    )
    parser.add_argument(
        "--no-experiment",
        action="store_true",
        help="Skip running QV circuits on hardware (default: runs experiment)",
    )
    parser.add_argument(
        "--num-circuits",
        type=int,
        default=1,
        metavar="N",
        help="Number of independent QV circuits per depth (1=quick test, 100+=full protocol)",
    )
    parser.add_argument(
        "--yes-per-depth",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After you approve a depth's estimated total, answer executor_run's own "
        "confirmation prompts for that depth automatically, if they match it (default: on). "
        "With --no-yes-per-depth, you answer every prompt.",
    )
    parser.add_argument(
        "--twirl-gates",
        action="store_true",
        help="Twirl the two-qubit gate layers (default: off)",
    )
    parser.add_argument(
        "--twirl-measures",
        action="store_true",
        help="Twirl the measurements; usually reduces false fails (default: off)",
    )
    parser.add_argument(
        "--randomizations",
        type=int,
        default=None,
        metavar="N",
        help="Twirling randomizations per circuit, with --twirl-gates or --twirl-measures "
        "(default: the server's, 32). The shots are spread over them.",
    )

    args = parser.parse_args()

    # Verify required environment variables
    if not args.model:
        print("Error: no model given. Pass --model or set LLM_MODEL.")
        return

    if not os.getenv("IBM_CLOUD_API_KEY"):
        print("Error: IBM_CLOUD_API_KEY environment variable not set")
        print("Create an API key at https://quantum.cloud.ibm.com/")
        return

    if args.randomizations is not None and not (args.twirl_gates or args.twirl_measures):
        print("Error: --randomizations needs --twirl-gates or --twirl-measures")
        return

    # Jobs are submitted to, and read from, this instance
    if (args.interactive or not args.no_experiment) and not os.getenv("IBM_QUANTUM_SERVICE_CRN"):
        print("Error: IBM_QUANTUM_SERVICE_CRN environment variable not set")
        print("Find your instance CRN at https://quantum.cloud.ibm.com/instances")
        return

    provider_env_vars = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "google": "GOOGLE_API_KEY",
    }

    env_var = provider_env_vars[args.provider]
    if not os.getenv(env_var):
        print(f"Error: {env_var} environment variable not set")
        return

    # Run the appropriate mode
    verbose = not args.quiet
    execution = {
        "twirl_gates": args.twirl_gates,
        "twirl_measures": args.twirl_measures,
        "randomizations": args.randomizations,
        "yes_per_depth": args.yes_per_depth,
    }
    if args.interactive:
        asyncio.run(interactive_mode(args.provider, args.model, args.backend, verbose, **execution))
    else:
        result = asyncio.run(
            run_qv_optimization(
                args.provider,
                args.model,
                args.depth,
                args.num_circuits,
                args.backend,
                verbose,
                not args.no_experiment,
                **execution,
            )
        )
        print(result)


if __name__ == "__main__":
    main()

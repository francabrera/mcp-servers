# Qiskit MCP Servers - Advanced Examples

This directory contains examples demonstrating the full power of combining multiple Qiskit MCP servers with advanced AI agent frameworks.

## Quick Start

1. From the repository root, install dependencies: `uv sync --group examples`
2. Set environment variables in a `.env` file (see [Environment Variables](#environment-variables))
3. Run: `uv run python examples/quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5`

Every hardware run is estimated first with a free dry run, and asks for your confirmation in the terminal before anything is submitted.

## Quantum Volume Finder

**A Deep Agent for Actual QV Measurement**

The Quantum Volume Finder is a multi-agent system that **finds the highest achievable Quantum Volume (QV)** for IBM Quantum backends through **actual hardware execution**.

Unlike simple analysis tools, this agent:
- **Runs experiments** on real quantum hardware
- **Reports actual results** (HOP values, job IDs)
- Uses **top-down search**: starts at max depth, works down until success
- Searches **ALL qubits** on the backend (not just first 10)

### What is Quantum Volume?

Quantum Volume (QV) 2^n is **achieved** when:
- Running n-qubit, depth-n random circuits
- Heavy Output Probability (HOP) > 2/3
- HOP = (shots resulting in heavy outputs) / (total shots)

### Two Modes

| Mode | Flag | Description |
|------|------|-------------|
| **Single-circuit** (default) | — | Quick test: 1 circuit per depth, HOP > 2/3 check |
| **Full protocol** | `--num-circuits 100` | Statistically rigorous: N circuits per depth, 97.5% CI test |

The single-circuit mode is a fast scout. For official QV certification, use `--num-circuits 100` (or more) which implements the full protocol from arXiv:1811.12926.

### Strategy: Top-Down Search

```
Start at depth 5 (QV-32)
    │
    ├─► Find optimal qubits (backend_find_layout, shape="compact": searches ALL qubits)
    ├─► Transpile circuit (hybrid_ai_transpile_tool)
    ├─► Estimate usage (executor_estimate, free dry run) → you confirm in the terminal
    ├─► Run (executor_run) → wait (job_wait_for)
    ├─► Calculate HOP (full counts read with qiskit-ibm-runtime)
    │
    ├─► HOP > 2/3? ──YES──► SUCCESS! QV-32 achieved
    │       │
    │      NO
    │       │
    ▼       ▼
Try depth 4 (QV-16)
    │
    ... repeat until success or depth 2
```

### Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    QUANTUM VOLUME FINDER                            │
│                      (Coordinator Agent)                            │
│                                                                     │
│  Implements top-down search: try max depth, work down until PASS   │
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

The work is split between two MCP servers and the script:

- **qiskit-ibm-runtime-mcp-server** (1.0.0+) reads backends, calibration, the best qubit layout (`backend_find_layout`), and job status (`job_wait_for`). It also runs the circuits: `executor_estimate` prices them with a free dry run, and `executor_run` runs them with the Executor primitive after you confirm. These two tools exist only when the server is not read-only, so the example starts it with `READ_ONLY_MODE=false`.
- **qiskit-ibm-transpiler-mcp-server** transpiles the QV circuit (`hybrid_ai_transpile_tool`).
- **The script** calls `executor_estimate` and `executor_run` itself, on an MCP session, with the transpiled circuits as OpenQASM 3 (up to 20 circuits per call, so `--num-circuits 100` makes 5 calls per depth). The circuits are already transpiled, so they are sent with `optimization_level=0` and no `initial_layout`, which keeps their physical qubits. The model chooses only the depth, the backend, and the qubits: the circuits never pass through it. The script then reads the full counts with the `qiskit-ibm-runtime` package, with the same API key and instance.

The agents get only the runtime server's read tools. The tools that `READ_ONLY_MODE=false` adds (the executor tools, and the ones that cancel, delete, or update) are left out of their tool lists.

### Confirming Runs

Nothing runs on hardware without a yes typed in your terminal:

1. **Once per depth.** The script calls `executor_estimate` for every group of up to 20 circuits, adds up the usage, and asks once:

   ```
   Depth 5 on ibm_kingston, 100 circuits x 4,096 shots: about 0.8 RU (free dry run). Run it? [y/N]
   ```

   Anything but `y` or `yes`, including an empty line, submits nothing, and the agent stops instead of retrying. If the instance or its plan has reached its limit, the script stops before it asks. Dry runs need a Flex, Premium, or On-Prem plan; on other plans the line says there is no estimate, and you are still asked.
2. **Each `executor_run` call asks again**, through MCP elicitation, with the server's own summary. The script's FastMCP clients carry an elicitation handler, so LangChain's `MCPAdapter` leaves the prompt to the script rather than raising a LangGraph interrupt. With `--yes-per-depth` (the default), the script answers that prompt itself, but only for the depth you just approved, and only if the prompt names the same backend, circuit count, shots, and twirling. Any other prompt is shown to you, and you answer it. With `--no-yes-per-depth`, you answer every prompt yourself.
3. **Clients without elicitation.** If the MCP client cannot show prompts, `executor_run` returns `confirmation_required` with a token. The script shows you the server's summary and re-sends the token only after you type yes.

Every job the server submits is tagged `mcp`. The server's `executor_run` takes no other tags.

### Twirling

`--twirl-gates` and `--twirl-measures` turn on Pauli twirling of the two-qubit gate layers and of the measurements, and `--randomizations` sets the random instances per circuit (the server's default is 32). All are off by default, and are passed to both the estimate and the run.

Measurement twirling usually reduces false fails: it turns biased readout errors, which push the counts toward particular bitstrings, into unbiased noise, so a backend that can pass is less likely to fail on readout alone. With twirling on, a circuit's shots are spread over its randomizations (4,096 shots are 32 randomizations x 128 shots), so the total shots, and the cost, stay about the same. The bit flips of measurement twirling are undone when the counts are read.

### Available Examples

| File | Description |
|------|-------------|
| `quantum_volume_optimizer.py` | Command-line QV finder with iterative experiments |
| `quantum_volume_optimizer.ipynb` | Interactive Jupyter notebook version |

### Prerequisites

From the repository root, install all example dependencies (including the MCP servers) with:

```bash
uv sync --group examples
```

This installs `deepagents`, `langchain[mcp]` (LangChain with its built-in MCP support, `MCPAdapter`), `langchain-anthropic`, and all Qiskit MCP servers. For the full QV protocol (`--num-circuits`), also install `scipy`: `pip install scipy`.

### Environment Variables

```bash
# Required
export IBM_CLOUD_API_KEY="your-ibm-cloud-api-key"
export ANTHROPIC_API_KEY="your-anthropic-api-key"
export LLM_MODEL="your-model-name"  # or pass --model; there is no default model

# Required to run experiments (jobs are submitted to, and read from, this instance)
# Find your CRN at https://quantum.cloud.ibm.com/instances
export IBM_QUANTUM_SERVICE_CRN="your-instance-crn"

# Optional: "false" by default here, because executor_estimate and executor_run are
# registered only on a server that is not read-only. Every run still asks you first.
# With "true", the example can analyze (--no-experiment) but not run circuits.
export READ_ONLY_MODE="false"
```

The transpiler MCP server reads `QISKIT_IBM_TOKEN`. If it is not set, the example passes `IBM_CLOUD_API_KEY` as that token.

### Running the QV Finder

**Find highest QV (runs experiments by default):**

```bash
# Single-circuit quick test
python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5

# Full QV protocol with 100 circuits per depth
python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --num-circuits 100

# The same, with measurement twirling (usually reduces false fails)
python quantum_volume_optimizer.py --model your-model-name --backend ibm_kingston --depth 5 --num-circuits 100 --twirl-measures
```

**Command-line options:**

| Option | Description | Default |
|--------|-------------|---------|
| `--backend BACKEND` | Backend to test (required for experiments) | Auto-select |
| `--depth N` | Maximum QV depth to try (2-20) | 5 |
| `--num-circuits N` | Independent circuits per depth (1=quick, 100+=full protocol) | 1 |
| `--no-experiment` | Analysis only, no hardware execution | Runs experiments |
| `--yes-per-depth` / `--no-yes-per-depth` | Let your yes to a depth's total answer `executor_run`'s prompts for that depth, or answer every prompt yourself | On |
| `--twirl-gates` | Twirl the two-qubit gate layers | Off |
| `--twirl-measures` | Twirl the measurements (usually reduces false fails) | Off |
| `--randomizations N` | Twirling randomizations per circuit; the shots are spread over them | 32 (the server's) |
| `--quiet` | Disable verbose activity logging | Verbose on |
| `--interactive` | Interactive mode for follow-ups | Off |
| `--provider` | LLM: `anthropic`, `openai`, `google` | `anthropic` |
| `--model MODEL` | Model name, as the provider names it (required) | `LLM_MODEL` |

**Examples:**

```bash
# Try up to QV-256 (depth 8)
python quantum_volume_optimizer.py --backend ibm_kingston --depth 8

# Full protocol with 50 circuits (faster than 100, still statistically meaningful)
python quantum_volume_optimizer.py --backend ibm_kingston --depth 5 --num-circuits 50

# Twirl gates and measurements, with 16 randomizations per circuit
python quantum_volume_optimizer.py --backend ibm_fez --depth 5 --num-circuits 100 --twirl-gates --twirl-measures --randomizations 16

# Answer every executor_run confirmation prompt yourself
python quantum_volume_optimizer.py --backend ibm_kingston --depth 4 --no-yes-per-depth

# Analysis only (no hardware)
python quantum_volume_optimizer.py --backend ibm_kingston --no-experiment

# Interactive mode
python quantum_volume_optimizer.py --backend ibm_kingston --interactive
```

**Prompts to try in interactive mode** (each run is estimated and asks you first):

- `Find the 5 best qubits for QV-32 on ibm_kingston, then run one QV circuit at depth 5 and give me its HOP.`
- `That failed. Try depth 4 on ibm_fez instead, on its best compact layout.`
- `What did the last run cost? Use job_get_metrics on its job.`
- `Draw the qubits you used on the ibm_kingston topology.`

### Expected Output

Before each depth runs, the script shows the estimate and waits for your answer:

```
[Estimate] depth=5: dry run 1/1...

Depth 5 on ibm_kingston, 1 circuit x 4,096 shots: about 0.12 RU (free dry run). Run it? [y/N] y
[Confirm] executor_run prompt matches the depth you approved: answered yes.
[Run] depth=5: job 1/1 submitted: d5jm8tivcahs73a0uf70 (1 circuit)
```

**Single-circuit mode** — the agent reports actual execution results:

```
## QV EXPERIMENT RESULTS

### Depth 5 (First Attempt)
- Backend: ibm_kingston
- Qubits: [45, 46, 47, 52, 53]
- Job ID: d5jm8tivcahs73a0uf70
- Shots: 4096
- HOP: 0.600
- Result: FAIL (HOP <= 0.667)

### Depth 4 (Second Attempt)
- Backend: ibm_kingston
- Qubits: [45, 46, 47, 52]
- Job ID: d5jm8tivcahs73a0uf71
- Shots: 4096
- HOP: 0.681
- Result: PASS (HOP > 0.667)

## CONCLUSION
Highest Achieved QV: 2^4 = 16
```

**Multi-circuit mode** (`--num-circuits 100`) — includes statistical analysis:

```
## QV EXPERIMENT RESULTS (Full Protocol)

### Depth 5 (100 circuits)
- Backend: ibm_kingston
- Qubits: [45, 46, 47, 52, 53]
- Mean HOP: 0.612
- CI Lower Bound: 0.598
- QV Achieved: NO (CI lower bound <= 0.667)

### Depth 4 (100 circuits)
- Backend: ibm_kingston
- Qubits: [45, 46, 47, 52]
- Mean HOP: 0.701
- CI Lower Bound: 0.689
- QV Achieved: YES (CI lower bound > 0.667)

## CONCLUSION
Highest Achieved QV: 2^4 = 16
Protocol: Full (100 circuits, 97.5% CI)
```

### Key MCP Tools

| Tool | Server | Purpose |
|------|--------|---------|
| `backend_list` | runtime | Lists backends with `queue_length` (for the least busy one) |
| `backend_get_properties` | runtime | Calibration summary, or per-qubit and per-coupler views |
| `backend_find_layout` | runtime | Finds the best connected qubit groups (`shape="compact"`, searches ALL qubits) |
| `hybrid_ai_transpile_tool` | transpiler | AI-powered circuit transpilation (accepts `backend_name`) |
| `executor_estimate` | runtime | Prices the circuits with a free dry run. Called by the script, not the agents |
| `executor_run` | runtime | Runs the circuits with the Executor primitive after you confirm. Called by the script, not the agents |
| `job_wait_for` / `job_get` | runtime | Polls until the job status is `Completed` |

HOP needs every bitstring's count, and `job_get_results` keeps only the 100 most frequent bitstrings per register, which is not enough for QV circuits of 7 or more qubits. So `calculate_hop` and `run_qv_depth_trial` read the full counts with the `qiskit-ibm-runtime` package, from the job id, and undo measurement-twirling flips (`measurement_flips.*`) the way `job_get_results` does. `job_get_results` and `plot` stay available to the backend analyst for summaries.

### Local Tools & Helper Functions

| Tool/Function | Purpose |
|---------------|---------|
| `transpile_qv_circuit` | Generates QV circuit and transpiles via MCP (keeps large data out of LLM) |
| `run_qv_job` | Estimates the transpiled circuit, asks you, and runs it with `executor_run` |
| `calculate_hop` | Reads the job's full counts and computes Heavy Output Probability |
| `run_qv_depth_trial` | Full protocol batch tool: N circuits → transpile → estimate → you confirm → run → wait → HOP → CI test |
| `generate_qv_circuit_with_ideal_distribution()` | Creates QV circuit + ideal heavy outputs |
| `calculate_heavy_output_probability()` | Calculates HOP from counts and heavy outputs |
| `analyze_qv_experiment_results()` | Statistical CI test for multi-circuit QV validation |

### Key Improvements Over Basic Analysis

1. **Actual Execution**: Runs circuits on real hardware, not just recommendations
2. **Iterative Search**: Automatically tries lower depths if higher ones fail
3. **All Qubits**: `backend_find_layout` searches the entire backend
4. **AI Transpilation**: Uses `hybrid_ai_transpile_tool` for optimized circuit mapping
5. **Full QV Protocol**: Optional `--num-circuits` for statistically rigorous certification
6. **Efficient Data Flow**: Large data (QASM, QPY, counts) stays in local tools, never through LLM
7. **Confirmed Runs**: Every run is estimated with a free dry run, and nothing is submitted without your yes

### Troubleshooting

**"Job stuck in QUEUED"**
- Quantum jobs can queue for minutes to hours
- Use least busy backends or wait

**"HOP always below threshold"**
- Try lower depth (--depth 3 or --depth 2)
- Hardware noise affects larger circuits more

**"The runtime MCP server has no executor_run tool"**
- `READ_ONLY_MODE` is `true`. Unset it, or set it to `false`, to run circuits.

**"No estimate (... Dry runs need a Flex, Premium, or On-Prem plan)"**
- Your plan has no dry run. You are still asked before anything runs; the line just has no RU figure.

**"No terminal to answer from: treating it as no"**
- The script needs an interactive terminal to confirm runs. Run it in a terminal, not with its input redirected.

**"MCP server not found"**
- Install from repo root: `uv sync --group examples`

**"No model given"**
- Pass `--model your-model-name` or set `LLM_MODEL`. Use a model your provider offers that supports tool calling.

## Individual Server Examples

Each MCP server has simpler examples in its own directory:

- [`qiskit-mcp-server/examples/`](../qiskit-mcp-server/examples/) - Local transpilation
- [`qiskit-ibm-runtime-mcp-server/examples/`](../qiskit-ibm-runtime-mcp-server/examples/) - IBM Quantum Runtime
- [`qiskit-ibm-transpiler-mcp-server/examples/`](../qiskit-ibm-transpiler-mcp-server/examples/) - AI transpilation
- [`qiskit-docs-mcp-server/examples/`](../qiskit-docs-mcp-server/examples/) - Documentation retrieval
- [`qiskit-gym-mcp-server/examples/`](../qiskit-gym-mcp-server/examples/) - RL-based circuit synthesis (community)

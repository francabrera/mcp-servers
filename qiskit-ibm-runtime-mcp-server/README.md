# Qiskit IBM Runtime MCP Server

[![MCP Registry](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fregistry.modelcontextprotocol.io%2Fv0.1%2Fservers%2Fio.github.Qiskit%252Fqiskit-ibm-runtime-mcp-server%2Fversions%2Flatest&query=%24.server.version&label=MCP%20Registry&logo=modelcontextprotocol)](https://registry.modelcontextprotocol.io/?q=io.github.Qiskit%2Fqiskit-ibm-runtime-mcp-server)

<!-- mcp-name: io.github.Qiskit/qiskit-ibm-runtime-mcp-server -->

Ask your AI assistant about your IBM Quantum Platform account in plain language: "How much of
our Premium plan have we used this month?", "Why did my last job fail?", "Which backend has the
lowest two-qubit error today?" The assistant looks the answer up in your account, so its reply
is based on your own usage, jobs, and backends.

MCP (Model Context Protocol) is an open standard for connecting AI assistants to tools and
data. Many assistants support it, such as Claude Code, Claude Desktop, IBM Bob, VS Code, and
Cursor, and agents built with frameworks like LangChain. Add this server to one of them, and the
assistant can work with your IBM Quantum accounts, instances, usage, backends, and workloads.

- [Why use it](#why-use-it)
- [What you can ask](#what-you-can-ask)
- [Install](#install)
- [Without an account](#without-an-account)
- [Add the Qiskit skills](#add-the-qiskit-skills)
- [Tips for better answers](#tips-for-better-answers)
- [What the server can change, and what it can't](#what-the-server-can-change-and-what-it-cant)
- [Security and privacy](#security-and-privacy)
- [Upgrading from an earlier version](#upgrading-from-an-earlier-version)
- [Reference](#reference)

## Why use it

Without the server, an assistant can only explain how IBM Quantum works in general, or write
code for you to run. With it, the assistant reads your own data, so you can:

- **Get answers, not code.** Ask a question and get the answer. You don't need to write a
  script, read API docs, or copy IDs between web pages.
- **Ask about everything at once.** One question can cover every instance, every region, and
  every user in an account. The assistant gathers and combines the data for you.
- **Get the platform's figures.** Usage, allocations, and limits come from the platform, in the
  same units as the IBM Quantum web UI (resource units, or RU), so the assistant has nothing to
  estimate.
- **Keep the context.** Ask follow-up questions: "Which of those jobs failed?", "Show me the
  results of the second one", "Chart it by week."

## What you can ask

These are example prompts. Write them your own way: the assistant works out what it needs to
look up.

### Plans, usage, and capacity

For account admins and anyone who manages a team's quantum budget.

- "How much of our plan have we used in the current period, and how much is left?"
- "Show our usage per day for the last 28 days as a chart."
- "Who are the top five users by usage on our Premium plan in the last 28 days?"

### Instances and allocations

- "List all our instances with their plan, region, allocation, and limit."
- "Which instances use most of their allocation, and which use almost none? Suggest how to
  rebalance the allocation between them."
- "Move 200 RU of allocation from team-a to team-b."

### IBM Quantum Functions

The assistant can check which functions you have access to, on which instance, and on which
business model. It can't grant access: that is set on your plan and instances.

- "Which IBM Quantum Functions can I use, and on which instances?"
- "Which IBM Quantum Functions does our Premium plan include, and which instances have each one
  enabled?"
- "How do I get access to an IBM Quantum Function I don't have yet?"

### Jobs, sessions, and batches

For researchers who want to follow their own work.

- "Did any of my jobs fail this week? Why did they fail?"
- "My job d4x… failed with error 1517. What does that mean, and how do I fix it?"
- "Plot the results of job d4x… as a histogram of the top 20 bitstrings."

### Backends and calibration

- "Which backends can I use, and how long are their queues right now?"
- "Which backend has the lowest two-qubit gate error today?"
- "Draw the topology of ibm_fez and color the qubits by readout error."

### Choosing qubits for a circuit

- "Find the best line of 20 connected qubits on ibm_kingston for my circuit."
- "Find the best compact group of 5 qubits for a Quantum Volume circuit, and draw it on the
  device."
- "The transpiler gave me this layout: [3, 4, 5, 6, 7]. Is there a better one on the same
  backend?"

### Running circuits

For anyone who wants to try a circuit without writing a script. Paste an OpenQASM 3 circuit,
or describe a small one and let the assistant write it.

- "How much would it cost to run this circuit on ibm_kingston with 4,096 shots?"
- "Run this Bell circuit on the least busy backend with 1,000 shots, and show me the counts."
- "Run my circuit with gate and measurement twirling, then plot the 20 most frequent
  bitstrings."
- "How much did that run actually cost, compared with the estimate?"

The server always estimates the cost first and asks you before it runs anything on a QPU.
Free estimates need a Flex, Premium, or On-Prem plan; on other plans it asks without one. If
the instance has reached its limit, it says so and runs nothing. Jobs it runs are tagged
`mcp`. Running circuits is off when `READ_ONLY_MODE=true`.

### Documentation

- "How do I set the optimization level in the transpiler?"
- "Find a tutorial that uses the Estimator primitive with error mitigation."
- "List all the tutorials."

## Install

The server runs on your computer, and your assistant starts it when it needs it. Setup takes
three steps: get an API key, install uv, and add the server to your assistant.

### 1. Get an IBM Cloud API key

You need an IBM Cloud account with access to IBM Quantum Platform. If you don't have one, sign
up at [quantum.cloud.ibm.com](https://quantum.cloud.ibm.com). A free plan is available.

Create an API key on the [IBM Quantum Platform](https://quantum.cloud.ibm.com) home page, or in
IBM Cloud under **Manage > Access (IAM) > API keys**. Copy the key when it is shown: you can't
see it again later. The server has the same access as the key's user, nothing more.

The key is optional. Without one, the server starts in public mode, with the documentation and
the public backend data only. See [Without an account](#without-an-account).

### 2. Install uv

The setups below run the server with `uvx`, from [uv](https://docs.astral.sh/uv/). `uvx`
downloads the server, and a Python version it can run on, the first time your assistant starts
it.

```bash
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# macOS with Homebrew
brew install uv

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

To use pip instead, install the server in Python 3.11 or later, then use the command
`qiskit-ibm-runtime-mcp-server` wherever the setups below run `uvx`:

```bash
pip install qiskit-ibm-runtime-mcp-server
```

### 3. Add the server to your assistant

Replace `<your-api-key>` with your key in the configuration for your assistant. After you add
the server, ask a first question, such as "Which IBM Quantum instances do I have?"

`IBM_CLOUD_API_KEY` is optional in every setup below: leave it out (in Claude Code, leave out
the `-e` line) to run the server [without an account](#without-an-account). Add it later to get
every tool, then restart the assistant or reconnect the server.

<details open>
<summary><strong>Claude Code</strong></summary>

Run this in a terminal:

```bash
claude mcp add qiskit-ibm-runtime --scope user \
  -e IBM_CLOUD_API_KEY=<your-api-key> \
  -- uvx qiskit-ibm-runtime-mcp-server
```

`--scope user` makes the server available in all your projects. Run `claude mcp list` to check
that it connects.

</details>

<details>
<summary><strong>IBM Bob</strong></summary>

1. In Bob, open **Settings**, then the **MCP** tab.
2. Click **Edit Global MCP** to open `~/.bob/settings/mcp.json`, which applies to all your
   workspaces. (**Edit Project MCP** opens `.bob/mcp.json` in your project instead.)
3. Add the server to `mcpServers`, and save the file:

   ```json
   {
     "mcpServers": {
       "qiskit-ibm-runtime": {
         "command": "uvx",
         "args": ["qiskit-ibm-runtime-mcp-server"],
         "env": {
           "IBM_CLOUD_API_KEY": "<your-api-key>"
         },
         "alwaysAllow": [],
         "disabled": false
       }
     }
   }
   ```

4. Check that the server shows as connected in the **MCP** tab.

Bob Shell reads the same files. Keep your key in the global file: a project's `.bob/mcp.json`
is often shared through version control, so don't put a key in one that is.

</details>

<details>
<summary><strong>Claude Desktop</strong></summary>

1. In Claude Desktop, open **Settings > Developer**, and click **Edit Config**. This opens
   `claude_desktop_config.json`.
2. Add the server to `mcpServers`, and save the file:

   ```json
   {
     "mcpServers": {
       "qiskit-ibm-runtime": {
         "command": "uvx",
         "args": ["qiskit-ibm-runtime-mcp-server"],
         "env": {
           "IBM_CLOUD_API_KEY": "<your-api-key>"
         }
       }
     }
   }
   ```

3. Quit Claude Desktop completely and open it again.

If the server doesn't start, Claude Desktop may not find `uvx`. Run `which uvx` (macOS and
Linux) or `where uvx` (Windows), and put the full path in `command`.

</details>

<details>
<summary><strong>VS Code</strong></summary>

Add a `.vscode/mcp.json` file to your workspace, or run **MCP: Open User Configuration** from
the Command Palette to add the server for all workspaces. VS Code uses `servers`, not
`mcpServers`. This configuration asks for your key the first time the server starts, and
stores it securely, so the key is not in the file:

```json
{
  "inputs": [
    {
      "type": "promptString",
      "id": "ibm-cloud-api-key",
      "description": "IBM Cloud API key",
      "password": true
    }
  ],
  "servers": {
    "qiskit-ibm-runtime": {
      "type": "stdio",
      "command": "uvx",
      "args": ["qiskit-ibm-runtime-mcp-server"],
      "env": {
        "IBM_CLOUD_API_KEY": "${input:ibm-cloud-api-key}"
      }
    }
  }
}
```

Then use the server from Copilot Chat in agent mode.

</details>

<details>
<summary><strong>Cursor</strong></summary>

Open **Cursor Settings > MCP**, and add a server. Or add it to `~/.cursor/mcp.json` (all
projects) or `.cursor/mcp.json` (one project):

```json
{
  "mcpServers": {
    "qiskit-ibm-runtime": {
      "command": "uvx",
      "args": ["qiskit-ibm-runtime-mcp-server"],
      "env": {
        "IBM_CLOUD_API_KEY": "<your-api-key>"
      }
    }
  }
}
```

</details>

<details>
<summary><strong>Other assistants and agents</strong></summary>

Any MCP client that can start a local (stdio) server works. Configure it to run the command
`uvx qiskit-ibm-runtime-mcp-server` with the environment variable `IBM_CLOUD_API_KEY` set to
your key. For a LangChain agent, see [examples](examples).

</details>

### Optional settings

Add these to the same `env` block as your key.

| Setting | What it does |
|---|---|
| `IBM_QUANTUM_SERVICE_CRN` | Your default instance, by its CRN. Questions about jobs and backends then default to it, and you can still ask about other instances. Without it, the assistant asks which instance you mean, or looks across all of them. |
| `READ_ONLY_MODE` | Set to `true` to turn off the tools that make changes or run circuits (see [below](#what-the-server-can-change-and-what-it-cant)). |

For charts as images, in assistants that show images, run the server with its `png` extra. Use
these `args` in place of `["qiskit-ibm-runtime-mcp-server"]`:

```json
"args": ["--from", "qiskit-ibm-runtime-mcp-server[png]", "qiskit-ibm-runtime-mcp-server"]
```

Every setting is listed in the [reference](docs/README.md#configuration).

### Troubleshooting

- **The server doesn't start, or the assistant says `uvx` was not found.** Put the full path to
  `uvx` in `command` (`which uvx` or `where uvx` shows it), and restart the assistant.
- **"Provided API key could not be found" or another 400 or 401 error from IAM.** The key is
  wrong or was deleted. Create a new one and update your configuration.
- **A question fails with a permission error.** The assistant tells you which IBM Cloud
  permission is missing. Ask your account admin for it.
- **The assistant says the server runs without an API key.** The server did not find
  `IBM_CLOUD_API_KEY`, so it started in public mode. Check that the key is in the `env` block
  of this server's entry, then restart the assistant or reconnect the server.
- **To test the server outside an assistant,** run the MCP Inspector:
  `npx @modelcontextprotocol/inspector uvx qiskit-ibm-runtime-mcp-server`.

## Without an account

You can try the server without an IBM Cloud account or API key. Without a key, it starts in
public mode and reads only public IBM Quantum data:

- **Documentation:** search and read the IBM Quantum guides, tutorials, API reference, and
  courses, and list every tutorial, guide, IBM Quantum Function, or tool (`docs_search`,
  `docs_get_page`, `docs_list`).
- **Public backends:** the backend list with status and queue length, each backend's
  configuration, topology, and calibration (the latest one, or an earlier one by date or
  calibration id), the best qubit layouts, and calibration and topology charts
  (`backend_list`, `backend_get_status`, `backend_get_configuration`, `backend_get_properties`,
  `backend_find_layout`, `plot`).

Ask, for example, "Which public IBM Quantum backend has the lowest two-qubit error today?" or
"Draw the topology of ibm_boston and mark the best 5-qubit chain."

An API key adds everything else: your accounts, instances, and usage, your jobs, sessions, and
batches, IBM Quantum Functions, running circuits, and every backend your instances can use. When you
ask about any of these without a key, the assistant calls `account_connect`, which shows how to
create a key (a free Open plan is available at
[quantum.cloud.ibm.com](https://quantum.cloud.ibm.com)) and where to set it.

To run the server without a key, add it with no `env` block:

```json
{
  "mcpServers": {
    "qiskit-ibm-runtime": {
      "command": "uvx",
      "args": ["qiskit-ibm-runtime-mcp-server"]
    }
  }
}
```

In Claude Code, run `claude mcp add qiskit-ibm-runtime --scope user -- uvx
qiskit-ibm-runtime-mcp-server`. To add a key later, add `"env": {"IBM_CLOUD_API_KEY":
"<your-api-key>"}` to the entry (or run the `claude mcp add` command in
[Install](#3-add-the-server-to-your-assistant)), then restart the assistant or reconnect the
server. In public mode, `IBM_QUANTUM_SERVICE_CRN`, `READ_ONLY_MODE`, and the executor settings
have no effect.

## Add the Qiskit skills

This server gives your assistant your account's data. To also help it write Qiskit code, add
the [Qiskit skills](https://github.com/Qiskit/skills): official, IBM-verified Agent Skills that
your coding assistant loads when a request matches them. They cover migrating code to the latest
qiskit-ibm-runtime, choosing error mitigation, sample-based quantum diagonalization (SQD),
simulating fermionic systems, and IBM Quantum Managed Workflows.

Install them in your assistant, not in this server:

- **Claude Code, IBM Bob, Cursor, and other coding agents:** run `npx skills add Qiskit/skills`
  and pick your agents. `npx skills update` keeps them current.
- **Claude Code plugin:** run `/plugin marketplace add Qiskit/skills`, then
  `/plugin install qiskit-ai-skills@qiskit`.

The skills and this server work together. For example, ask for help choosing error mitigation
for a job, and the assistant can check the backend's calibration and your plan's usage with the
server.

See the [Qiskit skills README](https://github.com/Qiskit/skills#installation) for every
assistant and option.

## Tips for better answers

- **Say whose data you mean.** "My jobs" means your own. "Our usage" or "everyone's usage"
  means the whole account. On a shared account, the difference matters.
- **Name the period.** "This month", "the last 28 days", or "since 1 March" gives you exactly the
  window you want. Without a period, plan questions follow the plan's own usage period.
- **Name the account or instance if you have several.** For example: "in the Research account"
  or "on the instance named team-a".
- **Ask for a chart.** The assistant can draw usage, job results, calibration data, and device
  topology, as text in the chat or as an image in assistants that show images.
- **Follow up.** The assistant remembers what it found earlier in the conversation, so you can
  narrow down or dig into one result.

## What the server can change, and what it can't

- **A few changes, when you ask.** Besides reading, the assistant can run circuits, cancel or
  delete jobs, change job tags, close sessions, and create, update, or delete instances,
  including their allocations and limits. Most assistants ask you to approve each tool call
  that makes a change.
  To turn these tools off, set `READ_ONLY_MODE=true`: the server then only reads, and the
  assistant points you to the IBM Quantum web UI for changes.
- **It asks before it spends usage.** Running a circuit uses your instance's usage, so the
  assistant first shows you an estimate and asks you to confirm. If your assistant can't show
  that prompt, the server returns a confirmation token instead. The token guards against
  mistakes, but it doesn't prove you said yes: an assistant can pass it back by itself. If
  that matters, use an assistant that shows the confirmation prompt, or set
  `READ_ONLY_MODE=true`, which turns off running circuits.
- **It sees and does only what you can.** The server uses your IBM Cloud API key, so it has
  exactly your access. If your access policies don't let you read an instance, see another
  user's data, or change an allocation, the assistant can't either, and it tells you which
  permission is missing.

## Security and privacy

- Your API key stays on your computer. The server uses it to get short-lived access tokens from
  IBM Cloud, and it talks directly to IBM Cloud and IBM Quantum Platform. It never writes the
  key to disk.
- The answers the server returns go to your AI assistant, and through it to the assistant's
  model provider, like anything else you share in the chat. Follow your organization's rules
  on which AI assistants can see account and usage data.
- Treat your API key like a password. Don't paste it into the chat, and don't commit a
  configuration file that contains it.

## Upgrading from an earlier version

Version 1.0.0 replaces the earlier versions of `qiskit-ibm-runtime-mcp-server` (0.6.3 and
before), and your existing configuration keeps working: if `IBM_CLOUD_API_KEY` and
`IBM_QUANTUM_SERVICE_CRN` are not set, the server reads your key from `QISKIT_IBM_TOKEN` and your
default instance from `QISKIT_IBM_RUNTIME_MCP_INSTANCE`.

The tools are new, so ask your assistant again rather than reusing prompts or scripts that
called the old tools by name. The earlier `run_sampler_tool` and `run_estimator_tool`, and the
example circuits under `circuits://`, are gone. The assistant now runs OpenQASM 3 circuits with
the Executor primitive, after an estimate and your confirmation: see
[Running circuits](#running-circuits) for example prompts.

1.0.0 needs Python 3.11 or later. `uvx` picks a suitable version for you. See the
[CHANGELOG](CHANGELOG.md) for every change.

## Reference

You don't need to know the tools to use the server: the assistant picks them. They fall into
these groups:

| Group | What the assistant can look up or do |
|---|---|
| Accounts and users | The accounts you can access, their plans and capacity, and their users |
| Instances | Instances, their plans, regions, allocations, limits, enabled IBM Quantum Functions, and live usage; create, update, or delete instances |
| Usage analytics | Usage totals and breakdowns by instance, backend, user, plan, or day |
| Workloads | Jobs, sessions, batches, and IBM Quantum Function runs, with their status, logs, circuits, results, and cost; cancel jobs, close sessions, and tag jobs |
| Backends | Available backends, queues, configuration, topology, and calibration data |
| Qubit layouts | The best chains, rings, grids, or compact groups of qubits from the latest calibration |
| Execution | Estimate the cost of running OpenQASM 3 circuits, and run them after you confirm |
| Charts | Charts of usage, job results, calibration data, and device topology |
| Documentation | Search and read the IBM Quantum documentation |

The [reference](docs/README.md) describes how the server works, every tool and setting, and
how to develop and test it.

## License

Apache License 2.0. See [LICENSE](LICENSE).

# Qiskit IBM Runtime MCP Server: reference

This page is for developers, and for anyone who wants to know how the server works. To install
and use the server, see the [README](../README.md).

The server has 45 tools. 34 read, and 11 make changes or spend usage (cancel or delete jobs,
replace job tags, close or update sessions, create, update, or delete instances, and estimate
or run circuits). `READ_ONLY_MODE=true` leaves the 11 out. Without an API key, the server runs
in [public mode](#public-mode) with 11 tools on public data. The assistant picks the tools; you
don't call them yourself.

- **IBM Cloud IAM authentication.** The server exchanges your API key for a short-lived bearer
  token and refreshes it automatically.
- **Several instances.** Set a default instance, and pass `instance_crn` to target another one
  on any call.
- **Several accounts.** Pass `account_id` to account-scoped tools to work in any account you can
  access.
- **Every region.** Workload searches and usage analytics ask every region the account uses and
  merge the answers.

## How it works

```mermaid
flowchart LR
    subgraph local["Your machine"]
        client["MCP client"]
        server["qiskit-ibm-runtime-mcp-server<br/>45 MCP tools<br/>IAM bearer token<br/>caches<br/>region selection from instance CRN"]
    end

    subgraph cloud["IBM Cloud"]
        iam["IAM"]
        qc["Quantum Compute API<br/>(one host per region)"]
        other["Other IBM Cloud APIs<br/>(instances, accounts, users, plans)"]
    end

    client <-->|"MCP tool calls over stdio"| server
    server -->|"API key for bearer token"| iam
    server -->|"HTTPS + bearer token<br/>to the instance's region"| qc
    server -->|"HTTPS + bearer token"| other
```

1. The MCP client starts the server as a subprocess on your machine, and calls tools over
   stdio. Only the IBM Cloud services run remotely.
2. On the first call, the server exchanges your API key with IAM for a bearer token. If the
   token is within 5 minutes of expiry, the server gets a new one. If the API rejects a token
   with a 401, the server also gets a new one and retries the request once.
3. Each tool sends one or more HTTPS requests with the bearer token, and returns the response
   as JSON. The Quantum Compute API has one host per region. The server reads the region from the
   instance CRN and sends the request to that region's host. `backend_list` can query
   instances in every region in one call.
4. Some tools combine several services. For example, `job_get` adds the user's name from User
   Management, and `account_get` adds plan names from the Global Catalog. `job_get_results` also
   decodes the raw result into readable counts. If no decoder matches the result's format, the
   tool returns the raw result and the reason. Its answer is kept under a size budget (see
   `IBM_QUANTUM_MCP_RESULTS_ANSWER_MAX_CHARS`).
5. If a request fails with a 401 or 403, the server checks whether your IAM policies grant the
   action that the tool needs. It adds the result to the error.

## Configuration

Copy the package's `.env.example` to `.env` and fill in your credentials, or export the variables directly.

### API key

| Variable | Description |
|---|---|
| `IBM_CLOUD_API_KEY` | IBM Cloud API key. The server exchanges it for IAM bearer tokens. If it is unset, the server reads `QISKIT_IBM_TOKEN`, the variable earlier versions of this server read. Optional: with no key from any source (or an empty one), the server runs in [public mode](#public-mode). |

### Optional

| Variable | Default | Description |
|---|---|---|
| `IBM_QUANTUM_SERVICE_CRN` | _(unset)_ | Default IBM Quantum instance CRN (Cloud Resource Name). If unset, the server reads `QISKIT_IBM_RUNTIME_MCP_INSTANCE`, the variable earlier versions read. With neither, instance-scoped tools return a `missing_instance` error unless the call passes `instance_crn`. |
| `IBM_CLOUD_API_BASE_URL` | _(unset)_ | Domain of an alternate IBM Cloud environment, for example `example.cloud.ibm.com`. Each service URL keeps its subdomain and path, and only `cloud.ibm.com` changes. For example, `quantum.cloud.ibm.com/api` becomes `quantum.example.cloud.ibm.com/api`. A per-service `*_BASE_URL` overrides this. |
| `READ_ONLY_MODE` | `false` | If `true`, the server does not register the 11 tools that create, update, delete, or cancel resources, or that run circuits: `executor_estimate`, `executor_run`, `instance_create`, `instance_update`, `instance_delete`, `instance_bulk_update`, `job_cancel`, `job_delete`, `job_replace_tags`, `session_update`, and `session_close`. Read tools stay available, and the server instructions and tool descriptions then point to the IBM Quantum web UI for changes. |

<details>
<summary>Advanced settings</summary>

Each `*_BASE_URL` below overrides `IBM_CLOUD_API_BASE_URL` for its own service only.

`executor_estimate` and `executor_run` use the `qiskit-ibm-runtime` SDK, which follows
`IBM_CLOUD_API_BASE_URL` and `IBM_QUANTUM_API_BASE_URL`. It derives its IAM and Resource
Controller hosts from `IBM_CLOUD_API_BASE_URL`, so `IBM_CLOUD_IAM_API_BASE_URL` and
`IBM_CLOUD_RESOURCE_CONTROLLER_API_BASE_URL` do not change them.

| Variable | Default | Description |
|---|---|---|
| `IBM_CLOUD_API_KEY_ENV_VAR` | _(unset)_ | Name of another environment variable to read the API key from. |
| `IBM_QUANTUM_API_BASE_URL` | `https://quantum.cloud.ibm.com/api` | Base URL of the Quantum Compute API. |
| `IBM_QUANTUM_API_VERSION` | `2026-04-15` | `IBM-API-Version` header sent on each Quantum Compute API request. |
| `USAGE_DATA_OPT_OUT` | _(unset)_ | Set to `True` to stop sending the `X-Qx-Client-Application` header, which names this server and its version in IBM Quantum usage statistics. It is the same variable `qiskit-ibm-runtime` reads. |
| `IBM_CLOUD_IAM_API_BASE_URL` | `https://iam.cloud.ibm.com` | IBM Cloud IAM token endpoint. |
| `IBM_CLOUD_RESOURCE_CONTROLLER_API_BASE_URL` | `https://resource-controller.cloud.ibm.com` | Resource Controller API, for instance listing and configuration. |
| `IBM_CLOUD_ACCOUNTS_API_BASE_URL` | `https://accounts.cloud.ibm.com` | IBM Cloud Accounts API, for account listing. |
| `IBM_CLOUD_USER_MANAGEMENT_API_BASE_URL` | `https://user-management.cloud.ibm.com` | User Management API, for account users and the user names on jobs and sessions. |
| `IBM_CLOUD_GLOBAL_CATALOG_API_BASE_URL` | `https://globalcatalog.cloud.ibm.com/api/v1` | IBM Cloud Global Catalog API, for plan names, descriptions, and visibility. |
| `IBM_QUANTUM_DOCS_BASE_URL` | `https://quantum.cloud.ibm.com` | Host of the public IBM Quantum documentation, for `docs_search`, `docs_get_page`, and `docs_list`. These calls send no credentials. |
| `IBM_QUANTUM_RESOURCE_ID` | `b6049020-80f4-11eb-a0f7-e35ec9b4054f` | Resource ID of the IBM Quantum service in the Resource Controller. |
| `IBM_QUANTUM_MCP_REGION_TIMEOUT_SECONDS` | `60` | The longest the server waits for one request to the Quantum Compute API, and for one instance in `backend_list` or one region in `account_get`. A slow instance or region then reports an `error` and the others are still returned. Raise it if healthy instances are slow. |
| `IBM_QUANTUM_MCP_EXECUTOR_MAX_SHOTS` | `10000000` | The most total shots (configurations times `shots`) one `executor_estimate` or `executor_run` call may request. Larger requests are rejected before any dry run. |
| `IBM_QUANTUM_MCP_DRY_RUN_TIMEOUT` | `120` | Seconds the server waits for the dry run of an `executor_estimate` or `executor_run`. If it expires, `executor_run` still asks the user, and says no estimate was available. |
| `IBM_QUANTUM_MCP_LARGE_RESPONSE_TIMEOUT_SECONDS` | `120` | The longest the server waits for a request whose response can be large: `job_get_results`, `job_get_logs`, `job_get_circuits`, and `job_get` with its params. Raise it if big job results time out. |
| `IBM_QUANTUM_MCP_SKIP_REGIONS` | _(unset)_ | Comma-separated Quantum Compute API regions to skip. The server sends no request to a skipped region. Its entry in `backend_list` (in `failed_instances`, or in `instances` with `view="instances"`) and in `account_get` has an `error` that says so. Use this for a region that is down. |
| `IBM_QUANTUM_MCP_RESULTS_ANSWER_MAX_CHARS` | `200000` | Size budget, in characters of JSON, of one `job_get_results` answer. Counts are cut to the 100 most frequent bitstrings per register, then decoded fields and raw fields are left out once they would go over it. When decoding succeeds, the data arrays in `raw` (such as base64 tensors) are left out regardless, since `decoded` holds the same data; pass `include_raw=true` to keep them; `truncated`, `truncation_notes` and `raw_omitted` say what was cut. Must be an integer of at least `10000`. Raise it if your MCP client handles large tool results. |
| `IBM_QUANTUM_MCP_DECODE_MEMORY_MB` | 25% of memory, at least `1024` (1 GiB) but at most half of memory, and never below `512` | Memory cap, in MB, of the child process that decodes `job_get_circuits` payloads. "Memory" is physical memory or, on Linux, the cgroup (container) memory limit if that is lower, so a 16 GiB machine gets 4096 and a 1 GiB container gets 512. `0` turns the cap off. Values from 1 to 511 are rejected: the child process alone uses about 140 MB, and it is replaced once a decode leaves it above half the cap. |
| `IBM_QUANTUM_MCP_DECODE_CPU_SECONDS` | `20` | CPU time one `job_get_circuits` decode may use. |
| `IBM_QUANTUM_MCP_DECODE_TIMEOUT_SECONDS` | `30` | Wall-clock time one `job_get_circuits` decode may take. |

</details>

The server reads the API key from the first of these sources that is set:

1. A `--api-key=` command-line argument.
2. The environment variable named by `IBM_CLOUD_API_KEY_ENV_VAR`. If `IBM_CLOUD_API_KEY_ENV_VAR`
   is set, the server uses that variable's value even if it is empty, and logs a warning on
   stderr if that variable is unset or empty.
3. `IBM_CLOUD_API_KEY`.
4. `QISKIT_IBM_TOKEN`, the variable earlier versions of this server read.

The server does not use `QiskitRuntimeService` or a saved account file. No tool writes
credentials to disk.

## Public mode

With no API key, the server starts in public mode and logs one line on stderr that says so. It
registers only the tools that work on public IBM Quantum data, marked **Public mode** in the
tables below:

- `docs_search`, `docs_get_page`, and `docs_list`, unchanged.
- `get_versions`, unchanged: `GET /v1/versions` needs no credentials.
- `backend_list`, `backend_get_status`, `backend_get_configuration`, `backend_get_properties`,
  `backend_find_layout`, and `plot` (the `backend_properties` and `topology` charts only), on
  the public backends. They have no `instance_crn`, `instance_crns`, or `region` inputs, and
  `backend_list` has no `view`. `calibration_id` and `updated_before` work as with a key.
- `account_connect`, in public mode only.

The backend tools read `/v1/public/backends` on the Quantum Compute service, at
`IBM_QUANTUM_API_BASE_URL` (or `IBM_CLOUD_API_BASE_URL`), with the same `IBM-API-Version` and
`X-Qx-Client-Application` headers as with a key, and no credentials. A backend id must be a
backend name (letters, digits, `_`, `.`, and `-`); any other id is refused before a request is
sent, with or without a key. With a key, job, session, function, and account ids and instance
CRNs are percent-encoded into their path segment, and an id that is empty, `.` or `..`, or has
`/`, `?`, `#`, `%`, or `\` (a CRN may have `/`) is refused the same way. A CRN whose region is
not a region name (letters, digits, and `-`) is refused too, so it cannot change the API host. They run the same views,
layout search, and charts as with a key. The public data has no status endpoint, so
`backend_get_status` returns the backend's entry in the public list. A backend outside the
public list gives the error `backend_not_found`, which lists the public backends, and a
`calibration_id` the service does not serve gives `calibration_not_found`.

`IBM_QUANTUM_SERVICE_CRN`, `READ_ONLY_MODE`, and the executor settings have no effect in public
mode. The server instructions say which tools are available and that accounts, instances, jobs,
usage, and running circuits need an API key.

## Running

```bash
qiskit-ibm-runtime-mcp-server
```

The server uses MCP over stdio. Protocol traffic goes to stdout, and all logs go to stderr. To
use it, point an MCP client at this command. Examples are Claude Desktop, the MCP Inspector, or a
LangChain agent with LangChain's built-in MCP support (`MCPAdapter`, from `langchain[mcp]`).

## Available Tools

### Identity

| Tool | Description |
|---|---|
| `account_get_current_user` | Identify the caller: IAM user id, name, email, and default account id. |

### Jobs

| Tool | Description |
|---|---|
| `job_get` | Get one job. |
| `job_wait_for` | Poll a job until it reaches a terminal status. Reports each status change. |
| `job_delete` | Delete a job. |
| `job_get_results` | Get a job's results, decoded into readable counts if possible. |
| `job_get_circuits` | Get the circuits a job was submitted with (Executor, Sampler V2, Estimator V2), decoded from QPY, compressed QPY or QASM3. |
| `job_get_logs` | Get a job's logs. |
| `job_cancel` | Cancel a running or queued job. |
| `job_get_metrics` | Get a job's timing and queue metrics. |
| `job_replace_tags` | Replace a job's tags. |
| `job_tags_list` | Search the tags used on an instance's jobs. |

#### `job_get_circuits` known limitations

`job_get_circuits` decodes circuit payloads that were submitted by whoever created the job, and a
crafted payload under 1 KB can ask for several GB of memory or minutes of CPU. The server therefore
decodes in a child process, one job at a time, and stops it when it goes over a memory cap (25% of
memory by default, at least 1 GiB and at most half the machine or container limit), 20 s of CPU time or 30 s of wall-clock time. The tool then returns a
`decode_error` that names the limit, and the next call starts a new child process. The child
process exits with the server. The settings above change the limits.

The child process is not given the API key or other credentials in its environment or arguments:
its environment holds only `PATH`, `HOME`, temporary-directory and locale variables. It runs as the
same OS user as the server, so it is a resource boundary, not a security boundary against code
execution.

The decoded circuits go to the assistant, so their text can try to give it instructions. The
server re-checks the child process's answer: it keeps only the expected fields, reduces gate and
argument names to letters, digits, and `_ . : -`, cuts other messages to 300 characters, and
returns at most 500 circuits. The tool description and the server instructions tell the
assistant to treat a job's circuits, tags, and metadata as data. QASM3 text and drawings are
returned as they are, under the text budget, so labels inside them still reach the assistant. Set
`READ_ONLY_MODE=true` if the assistant should not be able to make changes after reading jobs that
others submitted.

`job_get_results` and `plot` decode result payloads in the server process, in a worker thread so
other tool calls keep being served, and are not sandboxed: those payloads are written by the
Quantum Compute service, not by whoever ran the job, although their metadata can carry text the
submitter set. Results over 64 MB, or whose arrays (including compressed arrays and circuits in
the older result format) would need over 512 MB, are not decoded. The `job_get_results` answer is kept under
`IBM_QUANTUM_MCP_RESULTS_ANSWER_MAX_CHARS`.

The first `job_get_circuits` call in a server's life takes about 2 s longer, while the child
process imports Qiskit.

The memory cap is enforced by polling the child process (and any processes it starts) every 25 ms,
so a fast allocation can overshoot it by about 100 MB before it is stopped.[^rss] The input checks
(1,000 qubits, 64 MiB decompressed, 64 MiB of encoded text, a shared 200,000-character response
text budget) still apply inside the child process. A QASM register size must be built from integer
literals (a size given by a constant's name is refused), and a PUB's QPY must hold one circuit.

In a container, set `IBM_QUANTUM_MCP_DECODE_MEMORY_MB` well below the container's memory limit. If
the container's limit is reached first, the kernel's out-of-memory killer can stop the whole
container (in Kubernetes, `memory.oom.group` kills every process in it), not just the child
process. On Linux the default reads the cgroup memory limit, so it stays at or below half of it.

Concurrent `job_get_circuits` calls queue for the one child process with no wait limit: each waits
for the decodes before it, which are bounded only by their own limits.

Windows is supported on a best-effort basis and is not covered by CI. On Windows, a child process
left behind when the server is killed hard is no longer bounded by the server's watchdog, so its
current decode runs without limits. On macOS and Linux it exits at end of stdin, and the kernel CPU
limit still bounds the current decode.

[^rss]: On macOS the cap is approximate: RSS does not count memory the system has compressed, so a
    child process can hold more than the cap before it is stopped.

### Execution

Both tools are left out in `READ_ONLY_MODE`.

| Tool | Description |
|---|---|
| `executor_estimate` | Estimate the usage (RU) of running 1 to 20 OpenQASM 3 circuits with the Executor primitive. It transpiles, builds the program, and runs a free dry run on the backend's mock device (Flex, Premium, and On-Prem plans). Nothing is charged and nothing is submitted. |
| `executor_run` | Run the circuits for real, with optional gate and measurement twirling. It estimates first, asks the user to confirm (elicitation, or a `confirmation_token` without it), then submits a job tagged `mcp` and returns `job_id` and `instance_crn`. Follow it with `job_wait_for` and `job_get_results`. |

### Circuit execution

`executor_run` spends the instance's usage, so it never submits without a confirmation:

- With elicitation, the user sees the summary and the dry-run estimate, and answers yes or no.
- Without elicitation, the first call returns a `confirmation_token`. It is an HMAC of the
  exact arguments, valid for 10 minutes and for this server process only. It is not single-use:
  the same token can be presented again for the same arguments until it expires. This guards
  against submitting something the user did not see, but it does not prove a human said yes: an
  assistant can pass the token by itself. Elicitation is the confirmation that comes from the
  person. Use a client with elicitation, or `READ_ONLY_MODE=true`, if that matters.

The estimate's `remaining_ru` is the RU left under the instance's own limit, and is `null` when
the instance has no limit of its own. If the instance or its plan has reached its limit, the
estimate has `limit_reached_reason` (`instance_usage_limit` or `account_plan_exhausted`, as in
`instance_get_usage`), and `executor_run` refuses with the error `limit_reached` before it asks.

When nothing is submitted, `executor_run` and `executor_estimate` return `{error, message}`. The
codes are `invalid_qasm`, `too_many_qubits`, `too_large`, `invalid_arguments`,
`transpile_timed_out`, `instance_unavailable` (the service refused the instance),
`backend_not_found`, `backend_not_available` (paused or offline), `backend_unavailable` (the
backend could not be read), `dry_run_failed`, `limit_reached`, and `submit_failed`. An estimate
that has no figure says why in `reason`: `plan_has_no_dry_run`, `dry_run_failed`,
`dry_run_timed_out`, or `usage_pending`.

The circuits are OpenQASM 3 text that the user's own assistant wrote, so they are parsed and
transpiled in a worker thread, not in the decode sandbox that holds other users' job content.
The QASM parser does not execute code.

### Sessions

| Tool | Description |
|---|---|
| `session_get` | Get one session or batch, with a page of the jobs that ran in it. |
| `session_update` | Set whether a session accepts new jobs. |
| `session_close` | Close a session. |

### Workloads

| Tool | Description |
|---|---|
| `workload_find` | Search jobs, sessions, batches, and IBM Quantum Function executions across one or more instances in one call. Pass `function_id` to list the jobs and sessions one function ran. |
| `function_get` | Get one IBM Quantum Function: status, timeline, usage, compute, and the jobs and sessions it ran. |

### Backends

| Tool | Description |
|---|---|
| `backend_list` | **Public mode.** List backends, with their status and queue length. The default view has one entry per backend with the number of instances that can use it. `view="instances"` returns each instance's own listing, which is much larger on an account with many instances. To see which backends one instance can use, pass its CRN as `instance_crns`. |
| `backend_get_instances` | Find the instances that can use one backend. It asks every instance (or those in `instance_crns` or `region`), usually in one request per region. |
| `backend_get_properties` | **Public mode.** Get a backend's calibration properties. The default `summary` view has the gate error and gate length for each gate type. `qubits` and `couplers` give compact per-qubit and per-pair tables (T1, T2, readout and gate errors) with `sort_by`, `qubits` and `limit`. `raw` returns the full payload, which can have hundreds of thousands of characters. |
| `backend_get_configuration` | **Public mode.** Get a backend's static configuration, such as qubit count, coupling map, and basis gates. `view="topology"` returns only the coupling graph, with each coupler once. |
| `backend_get_status` | **Public mode** (from the public list). Get a backend's operational status and `queue_length` (the API's `length_queue`, renamed to match `backend_list`). |
| `backend_get_defaults` | Get a backend's default pulse-level settings. |
| `backend_find_layout` | **Public mode.** Find the best `line`, `ring`, `ladder`, `grid`, or `compact` group of N connected qubits on a backend from its latest calibration, to pass as `initial_layout`. Scores two-qubit gate error, readout error, and optionally T1/T2 and connectivity; says whether the search is exact. `qubit_weights` and `link_weights` weight each position of a chain for circuits that use some qubits or links more. With `score`, it scores your own layouts instead (such as a transpiler's pick), ranks them, and says why any cannot be used. Without `id`, it searches every backend the account can use and ranks them, and lists the backends where the shape does not fit. The instance is optional: with none given or configured, it picks one that can use the backend. Replaces `find_optimal_qubit_chains` and `find_optimal_qv_qubits` from 0.6.3. |

### Instances

| Tool | Description |
|---|---|
| `instance_get` | Get one instance: its name, region, plan (`plan_name` is the short name, as in `instance_list` and `account_get`), backends, RU limit, RU allocation, subscription, and enabled IBM Quantum Functions (`functions`, with each one's business model and permissions), from the Resource Controller record and the Quantum Compute API. `archived` is true if the RU allocation is 0. |
| `instance_get_usage` | Get an instance's live usage and limits in resource units and seconds. If the limit is reached, says why. `archived` is true if the RU allocation is 0. |
| `instance_list` | List the IBM Quantum instances in an account, with each one's region, plan name, resource group, exact RU limit and allocation, `archived`, and enabled IBM Quantum Functions (`functions`, as provider, name, and business model), with no extra call per instance. |
| `instance_create` | Create an IBM Quantum instance, with its limit and allocation in resource units or seconds. |
| `instance_update` | Change an instance's limit, allocation (in resource units or seconds), or allowed backends. Only the fields you pass change. An allocation of 0 archives the instance. |
| `instance_delete` | Delete an instance. |
| `instance_bulk_update` | Update several instances, with allocation decreases before increases. |

### Resource units and archived instances

Capacity and usage are moving from seconds to resource units (RU). RU is the preferred unit:

- `instance_create`, `instance_update`, and `instance_bulk_update` take `instance_limit_ru` and
  `usage_allocation_ru` next to the `*_seconds` arguments. Give the limit in one unit and the
  allocation in one unit. Giving the same value in both is rejected before the API is called. The
  platform computes the other unit and returns both.
- `instance_get_usage`, `account_get`, `workload_find`, and the job tools return RU fields next to
  the seconds ones. The Quantum Compute API's `GET /v1/instance` returns rounded seconds only, so
  `instance_get` takes the RU limit and allocation from the instance's Resource Controller record
  and returns no seconds fields. The server does no unit conversion. The rate between RU and seconds is not fixed,
  so do not convert one into the other. To see how a workload's RU was computed, use its
  `usage.details` or `job_get_metrics`.
- The analytics tools add `usage_ru`, `avg_usage_ru`, and `max_usage_ru` to each execution mode and
  `usage_ru` to `totals`. Functions usage, billed in RU only, is under `execution_modes.functions`.
- An instance is archived when its allocation in RU is 0, the rule the IBM Quantum web UI uses.
  The server adds `archived` to `instance_list`, `instance_get`, `instance_get_usage`,
  `instance_create`, and `instance_update`. The API has no such field: the server derives it from `usage_allocation_ru`,
  read from the Resource Controller record first. To archive an instance, set
  `usage_allocation_ru=0` with `instance_update`. To unarchive it, set the allocation above 0. A
  limit of 0 stops the instance from consuming, but it is not archived. An instance with no
  allocation is not archived.

### Analytics

| Tool | Description |
|---|---|
| `analytics_get_usage` | Get one usage total for the account, summed over every region. With no dates it covers all retained history. With a plan filter and no dates it follows the account config in `account_get`: a plan region with `start_time` and `end_time` uses that period (a Flex contract, or an Open subscription of a year), and one without uses the 28-day rolling window. |
| `analytics_get_usage_grouped` | Get usage grouped by a field, such as backend, instance, or user, with user and instance names. |
| `analytics_get_usage_grouped_by_date` | Get usage as a time series, one row per date. |
| `analytics_get_filters` | Get the filter values available for the analytics tools. |

### Documentation

These tools read the public IBM Quantum documentation. They need no instance, send no credentials, and stay available in `READ_ONLY_MODE`. Use `docs_search` to find the right page and section, then `docs_get_page` with a match `url` to read only that section. Use `docs_list` to see what a section has, such as every tutorial.

| Tool | Description |
|---|---|
| `docs_search` | **Public mode.** Search guides, tutorials, API reference, and courses. Returns hits grouped by page, with a `kind` for each page. Set `category` (`all`, `guides`, `tutorials`, `api`, `learning`) and, for API reference, `package`. |
| `docs_get_page` | **Public mode.** Read a documentation page, or one section of it selected by `#anchor`, as Markdown. Long content is cut at a paragraph boundary, and an `outline` lists the section anchors. |
| `docs_list` | **Public mode.** With no `section`, list the documentation's sections from the docs sitemap: docs sections (such as `tutorials` and `guides`, with their titles), API packages (`api/qiskit-ibm-runtime`), tools (`tools/samplomatic`), and IBM Quantum Functions (`functions/qunova-chemistry`), each with its page count, plus single pages. Pages of older API versions are left out. With a `section`, return its table of contents in sidebar order: each page's title, `url` (for `docs_get_page`), `group` (the headings above it), and `new`, cut at `limit` (default 200, at most 1000). Rows that `docs_get_page` cannot read (links off the docs site, and the REST API reference, whose result has a `note` pointing to the OpenAPI spec) have `readable: false`. An unknown section gives `section_not_found` with `close_matches`. Cached for 1 hour. |

The same data is available as MCP resources, in both modes: `docs://sections` (the section list)
and `docs://sections/{section}` (a section's whole table of contents, up to 1000 rows, such as
`docs://sections/tools/samplomatic`), as JSON.

### Charts

| Tool | Description |
|---|---|
| `plot` | **Public mode** (`backend_properties` and `topology` only). Chart a job's results (`chart="job_results"`), account usage (`chart="usage"`), backend calibration (`chart="backend_properties"`), or a QPU's topology (`chart="topology"`). Fetches its own data. Returns a text chart by default, or a PNG with `format="png"` (needs the `png` extra), plus the plotted numbers in `data` and notes on what was cut or merged. Available in `READ_ONLY_MODE`. |

Example (`chart="job_results"`, `width=60`, `height=15`):

```text
                    Job d4a1, pub 0: counts
   ┌───────────────────────────────────────────────────────┐
498┤████████████  █████████████                            │
415┤████████████  █████████████                            │
   │████████████  █████████████                            │
332┤████████████  █████████████                            │
249┤████████████  █████████████                            │
   │████████████  █████████████                            │
166┤████████████  █████████████                            │
 83┤████████████  █████████████                            │
   │████████████  █████████████ █████████████              │
  0┤████████████  █████████████ █████████████  ████████████│
   └──────┬─────────────┬─────────────┬─────────────┬──────┘
         00            11            01            10
count                      bitstring
```

### Connecting an account

| Tool | Description |
|---|---|
| `account_connect` | **Public mode only.** Say that the server runs without an API key, what a key adds, how to create one on IBM Quantum Platform (a free Open plan is available), and where to set it (`IBM_CLOUD_API_KEY` in the `env` of the server's entry in the MCP client's configuration, then restart or reconnect the server), with a configuration example. It sends no request. The assistant calls it for questions about accounts, instances, jobs, sessions, usage, IBM Quantum Functions, or running circuits. |

### Versions

| Tool | Description |
|---|---|
| `get_versions` | **Public mode.** Get API and runtime version information. |

### Accounts

| Tool | Description |
|---|---|
| `account_get` | Get an account's details and its IBM Quantum plans. Compact by default: one entry per plan, merged across regions, with the per-region capacity under `regions`, and with each plan's IBM Quantum Functions as provider, name, and business model (counted in `function_count`), and without null fields, the functions' permissions, `plan_description`, or the seconds fields. Pass `expand=true` for the full per-region shape. |
| `account_list` | List the IBM Cloud accounts the caller can access. |
| `account_list_users` | List the users in an account. |
| `account_list_resource_groups` | List the resource groups in an account. |

## Instance switching

Most tools take an optional `instance_crn` that targets one instance for that call, in place of
`IBM_QUANTUM_SERVICE_CRN`. If neither is set, the tool returns a `missing_instance` error. The error tells
the caller to run `instance_list` first.

Two tools work differently:

- `workload_find` takes a list of instance CRNs, or a region. It sends them all in one request,
  so it never returns a `missing_instance` error.
- `backend_list` sends the instances of each region together, in one comma-separated
  `Service-CRN` (up to 100 per request), and splits the answer by instance. It asks each instance
  on its own when the API refuses the batch (for example, because one instance is not
  authorized). If you pass no `instance_crns`, it queries every instance in the account, or
  in one `region`. Each request's answer is cached for 30 seconds. An instance that fails or times out has an
  `error` in its entry, and the other instances are still returned. The `backends` field maps each
  backend name to the instance CRNs that can use it.

## Cross-account access

Your API key belongs to one home account, but you can work in any account you can access:

1. Call `account_list` to see your accounts.
2. Pass an `account_id` to any of these tools: `account_get`, `account_list_users`,
   `account_list_resource_groups`, `instance_list`, `instance_create`, and the 4 analytics
   tools.

The analytics service requires an `Account-Id` header on each call. If you omit `account_id`,
the analytics tools send your default account.

## Development and testing

The server needs Python 3.11 to 3.14. Install it from source with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Qiskit/mcp-servers.git
cd mcp-servers/qiskit-ibm-runtime-mcp-server
uv sync --group dev --group test
```

Then run every check:


```bash
./run_tests.sh
```

This runs `ruff check`, `ruff format --check`, `mypy`, `bandit`, and `pytest` (with coverage).
It also checks that every source file has the Apache-2.0 license header.

To run one check or test file:

```bash
uv run ruff check src tests
uv run mypy --config-file mypy.ini src
uv run pytest tests/test_server.py -v
```

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - Unreleased

The first stable release. It replaces `qiskit-ibm-runtime-mcp-server` 0.6.3 and earlier with a
new server that calls the IBM Quantum Platform REST APIs directly, so an assistant can answer
questions about accounts, instances, usage, backends, and workloads with the platform's own
figures. Every tool is new.

### Added

- 45 tools in 9 groups: accounts and users, instances, usage analytics, workloads (jobs,
  sessions, batches, and IBM Quantum Function runs), backends, qubit layouts, execution, charts, and
  documentation. The [reference](docs/README.md) lists them.
- IBM Cloud IAM authentication: the API key is exchanged for a short-lived bearer token that is
  refreshed automatically.
- Every region and every account: workload searches and usage analytics ask every region the
  account uses and merge the answers, and account-scoped tools take an `account_id` for any
  account you can access.
- Usage and capacity in resource units (RU), with plan-aware default periods (a 28-day rolling
  window or a fixed contract period), and user and instance names on every row.
- The IBM Quantum Functions each plan includes (`account_get`) and each instance has enabled
  (`instance_get`, `instance_list`), with their business models.
- `backend_find_layout`: the best line, ring, compact group, ladder, or grid of qubits from the
  latest calibration, on one backend or across every backend. It replaces
  `find_optimal_qubit_chains` and `find_optimal_qv_qubits`.
- `plot`: charts of usage, job results, calibration data, and device topology, as text or PNG
  (PNG needs the `png` extra).
- `docs_search` and `docs_get_page`: search and read the IBM Quantum documentation.
- `docs_list`: the documentation's sections (tutorials, guides, API packages, tools, and Qiskit
  Functions, with page counts), or one section's table of contents. The resources
  `docs://sections` and `docs://sections/{section}` return the same data.
- Public mode: without an API key, the server starts with 11 tools: the documentation tools,
  `get_versions`, and the public backend data (`backend_list`, `backend_get_status`,
  `backend_get_configuration`, `backend_get_properties`, `backend_find_layout`, and the
  calibration and topology charts of `plot`), plus `account_connect`, which says how to add a
  key for everything else.
- Readable job results: counts for Sampler jobs, expectation values for Estimator jobs, and
  array shapes plus counts of classified registers (with measurement twirling undone) for
  Executor jobs. The raw arrays decoded already holds are left out unless `include_raw=true`.
- Bounded answers: large job results, logs, and circuits stay under a size budget, and job
  circuits are decoded in a resource-limited worker process.
- Requests send `X-Qx-Client-Application: qiskit-version-2/qiskit-ibm-runtime-mcp-server-<version>/qiskit`,
  so IBM Quantum can count this server's traffic. `USAGE_DATA_OPT_OUT=True`, as in
  `qiskit-ibm-runtime`, turns it off.
- `executor_estimate` and `executor_run`: run OpenQASM 3 circuits with the Executor primitive
  of the directed execution model, with optional gate and measurement twirling. Every run is
  estimated first with a free dry run on the backend's mock device (Flex, Premium, and On-Prem
  plans), and the user confirms through MCP elicitation before anything is submitted. Clients
  without elicitation get a confirmation token that is valid for the same arguments, and
  reusable, for 10 minutes. If the instance has reached its limit, or the plan has no capacity
  left, the estimate says so and `executor_run` refuses before it asks. Jobs are tagged `mcp`.
  `READ_ONLY_MODE=true` turns both off. They follow `IBM_CLOUD_API_BASE_URL` and `IBM_QUANTUM_API_BASE_URL`, like the other tools.
- `READ_ONLY_MODE=true` turns off the 11 tools that make changes or spend usage (cancel or
  delete jobs, replace job tags, close or update sessions, create, update, or delete instances,
  and run circuits).

### Changed

- **Breaking:** every tool is new. Prompts and scripts that call the 0.6.3 tools by name need
  updating.
- The API key is read from `IBM_CLOUD_API_KEY`, and the default instance from
  `IBM_QUANTUM_SERVICE_CRN`. The server falls back to `QISKIT_IBM_TOKEN` and
  `QISKIT_IBM_RUNTIME_MCP_INSTANCE`, so 0.6.3 configurations keep working.
- Tool descriptions and docs call Qiskit Functions by their new name, IBM Quantum Functions.

### Removed

- **Breaking:** `run_sampler_tool`, `run_estimator_tool`, and the `circuits://` resources.
  `executor_run` replaces them; it takes OpenQASM 3 and makes every execution choice explicit.
- **Breaking:** Python 3.10. The server supports Python 3.11 to 3.14.

### Security

- Job circuits, tags, and metadata are written by whoever submitted the job. The server bounds
  them (names, messages, and counts are cut to fixed sizes) and its tool descriptions tell the
  assistant to treat them as data, not instructions.
- Compressed legacy result values count toward the decode size limit before they are inflated,
  so a small payload cannot expand into a large one.
- The server does not install `orjson`, which has unpatched critical vulnerabilities
  (CVE-2026-111182, CVE-2026-111186, CVE-2026-111189, CVE-2026-120505, CVE-2026-120506). It
  requires `samplomatic>=0.22`, which uses the maintained `meteorjson` fork instead
  (Qiskit/samplomatic#429).

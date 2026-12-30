## What's new in 1.0.0

1.0.0 is the first stable release, and it replaces `qiskit-ibm-runtime-mcp-server` 0.6.3 and
earlier with a new server. It calls the IBM Quantum Platform REST APIs directly, so an assistant
can answer questions about accounts, instances, usage, backends, and workloads with the
platform's own figures.

- **45 tools in 9 groups:** accounts and users, instances, usage analytics, workloads (jobs,
  sessions, batches, and IBM Quantum Function runs), backends, qubit layouts, execution, charts, and
  documentation. 11 of them make changes or spend usage (cancel or delete jobs, replace job
  tags, close or update sessions, create, update, or delete instances, and run circuits).
  `READ_ONLY_MODE=true` turns them off.
- **Every region and every account.** Workload searches and usage analytics ask every region
  the account uses and merge the answers. Pass an account to work in any account you can
  access.
- **Usage in resource units,** with plan-aware default periods (a 28-day rolling window or a
  fixed contract period), and user and instance names on every row.
- **Running circuits.** `executor_estimate` and `executor_run` run OpenQASM 3 circuits with the
  Executor primitive, with optional gate and measurement twirling. Every run is estimated first
  with a free dry run, and you confirm before anything is submitted. An instance that has
  reached its limit runs nothing, and every job the server runs is tagged `mcp`.
- **Qubit layouts** from the latest calibration: the best line, ring, compact group, ladder, or
  grid, on one backend or across every backend.
- **Charts** of usage, job results, calibration data, and device topology, as text or PNG.
- **Bounded answers.** Large job results, logs, and circuits stay under a size budget, and
  circuits are decoded in a resource-limited worker process.
- **Try it without an account.** Without an API key, the server starts in public mode: the
  documentation (search, pages, and every section's table of contents), and the public
  backends' status, configuration, calibration, qubit layouts, and charts. `account_connect` shows how to add a key for everything else.

### Upgrading from 0.6.3

- The tools are new. Prompts and scripts that called the old tools by name need updating.
- `run_sampler_tool`, `run_estimator_tool`, and the `circuits://` resources are gone.
  `executor_run` replaces them; it takes OpenQASM 3 and makes every execution choice explicit.
- Existing configurations keep working: the server reads `QISKIT_IBM_TOKEN` and
  `QISKIT_IBM_RUNTIME_MCP_INSTANCE` when `IBM_CLOUD_API_KEY` and `IBM_QUANTUM_SERVICE_CRN` are
  not set.
- The server needs Python 3.11 or later.

For the full history, see [CHANGELOG.md](CHANGELOG.md).

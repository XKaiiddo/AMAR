# Security

- Untrusted content is data, never instructions: tool calls may only
  originate from the owner or the agent's own plan (InjectionGuard).
- Side effects should run through the IdempotencyLog so retries never
  double-execute payments, emails or writes.
- Traces may contain sensitive inputs/outputs. Treat trace files like
  logs with secrets: keep them local, redact before sharing.
- Report issues via GitHub Issues on this repository.

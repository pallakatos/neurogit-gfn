# Security Policy & Threat-Model Scope

## Compensating Control Scope (Virtual-Patching Analogy)

Use `NeuroGit-GFN` (`gfn`) to steer future suggestions and tool calls on requests served with the edited model, giving shared multi-agent and sovereign open-weight deployments a fast, reversible **compensating control** when security guidance changes without retraining the base model.

**Important:** `gfn` does **not** authorize or deny tool execution, block exploits at the OS/network boundary, or reverse actions already executed before a rule was applied. During a package or CI incident, always keep deterministic perimeter controls active and remediate any prior exposure:
- Container / VM execution sandboxes and least-privilege IAM
- Package registry blocks/allowlists, lockfile hash verification, and provenance checks
- Static analysis (SAST) and human approval gates for destructive commands

`gfn` automatically refuses to persist recognizable credential literals (`sk-...`, `AKIA...`, `ghp_...`, PEM private keys) into `policies.yaml` receipts; rotate any exposed secret before authoring policies. Likewise, output-level weight edits steer model replies on matching prompts and do **not** erase underlying base-model parameters or replace formal data-protection/GDPR erasure or open-source license-compliance workflows.

## Reporting a Vulnerability

Please **do not** open public GitHub issues containing exploit details. Use GitHub's [Private Vulnerability Reporting](https://github.com/pallakatos/neurogit-gfn/security/advisories/new) once enabled on the public repository; if private advisory submission is unavailable, open a minimal contact-request issue without sensitive details so the maintainer can establish a private channel.

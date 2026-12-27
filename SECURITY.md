# Security Policy

## Supported versions

Security fixes are applied to the latest version on the default branch. No older release line is currently supported.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability.

Use the repository's private security-advisory reporting channel. Include:

- the affected version or commit;
- a minimal reproduction;
- expected and observed behavior;
- impact and realistic threat model;
- any suggested mitigation.

Do not include credentials, private data, or live exploit targets. Reports are acknowledged when a maintainer is available; no fixed response-time guarantee is made.

## Scope

Relevant issues include dependency compromise, unsafe deserialization, arbitrary code execution, integrity failures, or numerical behavior that can silently invalidate security-sensitive decisions.

Ordinary floating-point approximation limits are not security vulnerabilities when they match the documented contract. Undocumented silent corruption is in scope.

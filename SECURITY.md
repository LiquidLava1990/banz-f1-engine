# Security Policy

## Supported Versions

Security updates are provided for the latest release on the `main` branch.

| Version | Supported |
| :--- | :--- |
| `main` (v1.x) | Yes |
| `< 1.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report vulnerabilities privately through one of the following channels:

1. **GitHub Security Advisories** (preferred): open a private security advisory under the repository's **Security -> Advisories -> Report a vulnerability** tab (`https://github.com/LiquidLava1990/banz-f1-engine/security/advisories/new`).
2. **Direct Maintainer Contact**: contact `@LiquidLava1990` via GitHub with `[SECURITY]` in the subject line.

Please include:
- A clear description of the vulnerability and affected component (e.g., HTTP/SSE API server, prefix router, weight packer, model runner, or runtime engine).
- Minimal reproduction steps or proof-of-concept inputs.
- Potential impact (authentication/route bypass, prompt/prefix cross-tenant leakage, memory corruption, DoS, or arbitrary code execution).

## Triage and Disclosure Timeline

- **Acknowledgement**: within 3 business days.
- **Initial triage & severity assessment**: within 7 business days.
- **Fix & coordinated disclosure**: target within 30 days for critical/high-severity issues, with credit to the reporter upon request.

# Security Policy

## Supported use

This repository is research software. The local web interface is a
development-only, single-operator tool. It is not a supported production
service and must not be exposed to a LAN, public internet, reverse proxy,
remote tunnel, or shared untrusted machine.

Security fixes are considered for the current development branch. There is no
formal support or response-time guarantee for older commits or releases.

## Reporting a vulnerability

Please do not publish suspected vulnerabilities, exploit code, credentials,
personal data, or memory contents in a public issue or discussion.

Use GitHub's **Report a vulnerability** option on this repository to submit a
private vulnerability report when that feature is available. If private
vulnerability reporting is unavailable, contact the repository maintainer
privately through their GitHub profile and request a secure reporting channel.
Share only the minimum information needed to reproduce the issue.

A useful report includes:
- The affected commit or branch and relevant environment details.
- A concise description of the security impact.
- Reproduction steps or a minimal proof of concept, avoiding real user data.
- Any suggested mitigation, if known.

Please allow the maintainer reasonable time to investigate and prepare a fix
before public disclosure. Do not access, modify, or retain data belonging to
other people while investigating.

## Known limitations

The local web interface does not implement authenticated identity, secure
multi-user sessions, encryption at rest, encrypted backups, or production
rate limiting. Its loopback binding and request checks are defense-in-depth,
not a production security boundary. Optional Gemini-backed questions transmit
the question and retrieved memories to the configured external provider after
the user enables the feature and confirms each request.

Deleting a memory from the live database does not remove copies in backups,
exports, snapshots, sync services, or external providers. Do not use this
prototype for sensitive data or rely on it for regulated-data handling.

See [the local web interface documentation](docs/LOCAL_WEB_INTERFACE.md) for
the complete deployment restrictions and production requirements.

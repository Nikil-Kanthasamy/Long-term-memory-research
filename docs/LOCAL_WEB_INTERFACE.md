# Local Web Interface

Status: development-only, single-operator interface. This is not a production
multi-user web application and must not be exposed to a LAN, public internet,
reverse proxy, tunnel, or hosting platform.

## What it provides

- Browse up to 100 active memories in one configured local user partition; the listing is bounded in SQLite before rows are loaded.
- Search those memories lexically without calling an embedding provider.
- Add a memory directly to SQLite without an AI call.
- Delete an individual live memory.
- Optionally ask a question using the existing Gemini-backed answer path.

The interface reuses the existing MemoryStore and memory.answer implementation.
It does not add a second database or a browser-supplied user identifier.

## Run locally

From the repository root, after installing the project:

    python -m pip install -e .
    export LTM_WEB_USER_ID='your-existing-local-user-id'
    ltm-web

Then open http://127.0.0.1:8765.

Optional settings:

- LTM_DB_PATH: SQLite database path (same setting used by the CLI).
- LTM_WEB_HOST: numeric loopback address only; defaults to 127.0.0.1.
- LTM_WEB_PORT: port from 1024 through 65535; defaults to 8765.
- LTM_WEB_ENABLE_GEMINI=1: permits the optional AI answer endpoint. The UI
  still requires a fresh per-request checkbox confirmation; the checkbox resets
  after each submission. A configured GEMINI_API_KEY is also required for
  provider-backed answers.

The server refuses non-loopback bind addresses. The selected user partition is
read only from LTM_WEB_USER_ID in the server process; clients cannot override
it. Manual memory creation and lexical search do not call Gemini.

## Security boundaries and limitations

- This is a local, single-operator development tool, not account authentication.
  Anyone who can operate the same local browser profile or access the local
  machine under the same account may be able to use it.
- Do not run it on a shared machine with untrusted local users.
- Do not expose the port using 0.0.0.0, a reverse proxy, port forwarding,
  remote tunnel, public hosting, or a container network.
- There is no user registration, password login, multi-tenant session layer,
  CSRF token service, encrypted transport, or production rate limiting.
  Loopback binding, Host/Origin checks, a custom mutation header, content
  security policy, and small request limits are defense-in-depth for local use;
  they are not a substitute for production authentication and authorization.
- AI requests send the question and retrieved memories to the configured
  Gemini endpoint. Review provider terms and data handling before enabling it.
- Deleting a memory removes it from the live database only. It does not erase
  backups, exports, filesystem snapshots, sync copies, or provider-side data.
- The server suppresses access logs because URLs and query strings can contain
  user-entered text. It returns generic errors rather than raw provider details.

## Production requirements

Do not promote this interface to a hosted multi-user application until a
separate implementation adds and independently tests authenticated identity,
server-side account mapping, secure sessions, CSRF protection, tenant isolation,
rate limits, encrypted storage/backups, secret management, privacy/export/
deletion workflows, monitoring, and deployment recovery. A formal security
review is also required.

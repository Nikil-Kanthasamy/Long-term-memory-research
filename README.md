See [Privacy and Security Threat Model](docs/PRIVACY_SECURITY_THREAT_MODEL.md) for trust boundaries, regression coverage, and known limitations.\n\n[object Object]

The local SQLite file is restricted to owner read/write permissions on POSIX systems. SQLite connections also enable secure-delete page overwrites and a 5-second busy timeout. These are defense-in-depth controls, not database encryption or guaranteed physical erasure; protect backup locations and host storage separately.

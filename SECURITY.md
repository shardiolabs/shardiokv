# Security Policy

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately rather than opening a
public GitHub issue:

- Use GitHub Security Advisories on `shardiolabs/shardiokv` ("Report a
  vulnerability" under the Security tab), or
- Email `security@shardio.ai` with reproduction details and affected version.

We aim to acknowledge reports within 48 hours and coordinate a fix and release
before public disclosure.

## Security Boundary Overview

`shardiokv-daemon` is a local-only Unix domain socket service (`0700` launch
directory, `0600` socket, `SO_PEERCRED` same-UID check, constant-time 256-bit
launch token passed via `0600` file, `fstat`-validated `memfd` pools,
`MSG_CMSG_CLOEXEC`, BLAKE3-hashed disk filenames, atomic `0600` L2 files with
`POSIX_FADV_DONTNEED`, and strict `retention: zero` refusal). It never opens a
TCP listener.

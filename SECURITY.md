# Security

LeRealityNet is research code that runs locally. Two things are still worth reporting privately:

- **Loading untrusted files.** Checkpoints are PyTorch files and recorded takes are directories of
  arrays; a crafted file could exploit the loaders. Only load checkpoints and takes you trust.
- **Anything in the repository that should not be public** (credentials, personal data).

Report security issues privately to Luc Leroy at [luc@movendi.ai](mailto:luc@movendi.ai).
Include the affected commit or version, reproduction steps and likely impact. Do not post
credentials, private recordings or other sensitive material in a public issue.

This is a project with one maintainer; no guaranteed response time or supported-version window
is currently offered. GitHub private vulnerability reporting must still be enabled on the new
repository; email is the documented reporting route until then.

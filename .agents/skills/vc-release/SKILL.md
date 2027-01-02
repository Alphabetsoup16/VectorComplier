---
name: vc-release
description: Prepare, audit or troubleshoot VectorCompiler GitHub Releases, PyPI distributions and Homebrew packaging.
---

Verify any claims about generation, checks and token counts against the exact artifact being released. Do not carry performance numbers from another execution path into release notes.

Follow docs/DEVELOPMENT.md and packaging/README.md. Check the current tag, main revision, Cargo manifests and locks including vc-py, SDK version and the actual channel inventories. Separate code merge approval from permission to tag, publish or update a tap.

1. Inspect .github/workflows/publish-pypi.yml and its reusable workflows. For a dry run use a branch, never a tag. Run the release helper tests and the local checks for the affected paths. Check both CLI versions and import the installed wheel in a clean environment.
2. Require full CI for the same revision, both native targets with matching checksums and the tested SDK distributions. If a platform is missing, investigate the build. Preserve existing tags and assets. Reuse original artifacts when retrying and stop on differing bytes.
3. After authorized publication, verify GitHub downloads and hashes, PyPI installation and the Homebrew formula against published assets. Check the executable paths used by the shell and MCP client. Report each channel independently, including pending or disabled publication.

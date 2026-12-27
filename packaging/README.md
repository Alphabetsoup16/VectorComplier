# Release packaging

The [Homebrew formula](homebrew/manifold.rb) installs `manifold` and `vectorc` from GitHub release archives. The [shell installer](../scripts/install.sh) uses the same release assets. [`sync-packaging.sh`](../scripts/sync-packaging.sh) derives installer and formula digests from published assets.

The [release workflow](../.github/workflows/release.yml) builds and publishes the archives. The [PyPI workflow](../.github/workflows/publish-pypi.yml) builds and tests the [Python SDK](../sdk/python/README.md) wheel. Follow the [development guide](../docs/DEVELOPMENT.md) for release checks and version synchronization.

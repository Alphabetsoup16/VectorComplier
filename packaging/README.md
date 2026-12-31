# Release packaging

The [Homebrew formula](homebrew/manifold.rb) installs `manifold` and `vectorc` from GitHub release archives. The [shell installer](../scripts/install.sh) uses the same release assets. [`sync-packaging.sh`](../scripts/sync-packaging.sh) derives installer and formula digests from published assets.

The [release coordinator](../.github/workflows/publish-pypi.yml) waits for CI, both [native archives](../.github/workflows/release.yml) and the tested [Python SDK](../sdk/python/README.md) distributions before publishing. Follow the [development guide](../docs/DEVELOPMENT.md) for release checks and version synchronization.

Both workflows run the repository privacy tests on the release commit. Before uploading, they [check archive membership](../scripts/check_release_artifacts.py). The native tarballs ship the two executables. The SDK wheel ships the tracked top-level package modules and the public model manifest. The source archive also includes the tracked SDK tests and build inputs. The check compares packaged source files to the checkout and checks the generated package metadata separately.

Run `python -m pytest scripts/test_release_artifacts.py sdk/python/tests/test_privacy_hygiene.py` to exercise the checks locally.

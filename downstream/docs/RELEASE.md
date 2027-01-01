# Package Tundra v0.3.1

The Linux x86_64 build for sm_86 produces
`tundra-0.3.1-linux-x86_64-cuda12.8.tar.gz`. The packaging command uses
that name for both geometries, so keep the output directories separate.
For distribution, name the Flash-Next copy
`tundra-0.3.1-flash_next-linux-x86_64-cuda12.8.tar.gz` and generate its
checksum file under the new name.
The package includes the Terminal and the native programs. Install
Python, the listed dependencies, a compatible driver and CUDA 12.8
libraries separately. Supply your own weights and model configuration.

## Linux packages

```sh
for geometry in q4_lite flash_next; do
  build="engine/build/release-$geometry"
  out="dist-$geometry"
  loop=OFF
  if [ "$geometry" = flash_next ]; then loop=ON; fi
  cmake --preset ampere-first -S engine -B "$build" -DSTRATA_GEOMETRY="$geometry" \
    -DAMPERE_LOOPED_FLASH_NEXT="$loop" -DSTRATA_BUILD_TESTS=ON \
    -DSTRATA_GLIMMER_SM86=ON -DSTRATA_NANO_SM86=ON
  cmake --build "$build" --target ModularSpillGate SpillGate ampere-products -j 10
  python3 downstream/ci/package.py "$build" --version 0.3.1 --arch 86 --out "$out"
  python3 tools/packaging/release/scan_tar_abi.py "$out"/*.tar.gz --ceiling 2.34
  (cd "$out" && sha256sum -c SHA256SUMS)
done
```

Use a new output directory for each run (`--out`). The packaging step
checks the SASS targets with cuobjdump, removes build paths from staged
Linux programs, hashes each file, verifies the unpacked component and
parses the generated candidate feed. The release workflow runs SpillGate
on Linux. Windows checks image targets, hashes and the unpacked launcher.
Do not infer Windows spill counts from Linux measurements.

## Archive smoke test

Run `bash downstream/ci/docker_smoke_linux.sh path/to/archive.tar.gz` on each Linux archive. This starts a disposable CUDA runtime container without GPU access, checks the packaged programs and verifies the launcher. Run a separate hardware test for inference. Keep both geometries distinct when publishing. The dated nightly workflow checks both variants before replacing the rolling release.

## Offline signing

The manifest has a null signature. The detached signature file contains
placeholders. Nothing in CI reads a private key. Before release, verify
the trusted build and hashes, unpack into a separate directory per target,
run the real device and model checks, then follow `tools/packaging/UPDATES.md`.
Use `tools/packaging/feed_tool.py sign-package` with the offline project key
on each reviewed folder. Repack the signed folders with `pack-engine`,
using a tundra prefix and the correct archive format for each OS.
Regenerate the feed from these new entry files with `build-feed`, a higher
sequence and an expiry. Check `verify-feed` with the trusted public key.
Regenerate checksums after signing and repacking. Never distribute the
unsigned template or reuse its hashes as a signed update.

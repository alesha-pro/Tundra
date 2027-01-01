# Updating Tundra

One command moves your Tundra folder to the newest release. Your models, your profiles and your Python
environment stay exactly where they are.

```sh
bin/tundra update            # Linux
bin\tundra.cmd update        # Windows
```

Tundra shows what is installed, what is new, and asks before it changes anything. Add `--yes` to skip the
question in a script.

## What an update touches

A release folder has two kinds of files.

- Release files: `bin/`, `terminal/`, `configs/`, `docs/`, `licenses/`, the `tundra*` programs, the license
  texts and `install-meta.json`. The archive lists these in `install-meta.json`. Only these are replaced.
- Your files: `models/`, every profile such as `qwen4.json` or `hy41.json`, `.venv/`, `.tundra-cache/`,
  logs and anything else you added. An update never moves, changes or deletes them. A file you put inside a
  release folder, for example your own profile in `configs/`, is carried over to the new version too.

A new release can bring a top-level file you may already have made yourself, such as `start.sh` or
`start.ps1`. Your file is then kept next to the new one as `start.sh.mine` (the update tells you), and a
rollback gives it back its old name.

Before anything is unpacked, the download is checked against the SHA-256 list published with the release. If
the numbers do not match, or the archive tries to write outside its own folder, the update stops and nothing
in your folder changes.

## Check first

```sh
bin/tundra update --check      # installed version, newest version and its highlights; changes nothing
bin/tundra update --dry-run    # also downloads and verifies the archive and lists every change; changes nothing
```

## Stable and nightly

`stable` is the default and follows the normal releases. `nightly` follows a rolling test build that is
rebuilt often and may break.

```sh
bin/tundra update --nightly             # the same as --channel nightly
bin/tundra update --channel stable      # back to normal releases
bin/tundra update --tag v0.3.1          # one exact release
```

The scheduled Linux build runs at 03:00 UTC. It builds separate `q4_lite` and `flash_next` archives, checks their runtime compatibility and runs a Docker smoke test before updating the rolling pre-release. A failed run can leave the last passing build in place. Keep the geometry that matches your installed model.

For a Docker deployment, select the desired `TUNDRA_VERSION` and rebuild the image. Retain the mounted model and configuration directories.

## Going back

The files an update replaced are kept in `.tundra-backup/previous/` until the next update. One command puts
them back:

```sh
bin/tundra update --rollback
```

Only the last step can be undone. A second update replaces the kept copy.

## Windows

Windows does not let a running program replace its own files. On Windows the update downloads, verifies and
unpacks the new version first. Then it opens a small window that waits until Tundra has closed and swaps the
files. A file that is busy for a moment, for example while a virus scanner reads it, is tried again a few
times. If it stays in use, that window says so and `bin\tundra.cmd update --rollback` restores the old version.

The Windows update cannot work in a folder whose path contains `%` or `"`. Move the Tundra folder to a path
without them first; spaces, brackets, `&` and `^` are fine.

## Folders from v0.2.2 and older

The `bin/tundra` of these releases does not have this update command yet. For that first update, take
`terminal/strata_cli/updater.py` from the release you are moving to and run it once against your folder. It
needs nothing but Python:

```sh
python3 updater.py --install-dir /path/to/tundra --check
python3 updater.py --install-dir /path/to/tundra
```

Older archives have no `install-meta.json`. The updater recognises the main and the Flash-Next build of every
earlier Linux release by its `tundra` program. If it cannot tell, it asks you to name the build:

```sh
python3 updater.py --install-dir /path/to/tundra --geometry q4_lite      # the main Linux archive
python3 updater.py --install-dir /path/to/tundra --geometry flash_next   # the Flash-Next archive
```

After that first update, `bin/tundra update` works as described above.

## Source checkouts

A folder cloned with git is updated with git, not with an archive. `bin/tundra update` prints the steps.
`bin/tundra update --apply-git` runs `git pull --ff-only` for you, and only when you have no uncommitted
changes. Build the engine again afterwards.

## Update notice

Once a day `bin/tundra serve` asks GitHub, in the background, whether a newer release is out. It waits at
most two seconds, sends nothing but its version in the request header, and stays silent when you are
offline. When there is something new you see one line:

```
Update available: Tundra 0.3.1 (you have 0.2.2). Run 'bin/tundra update' to upgrade.
```

Turn it off with `bin/tundra serve --no-update-check ...` or by setting `TUNDRA_NO_UPDATE_CHECK=1`. It is
also off, without any request, for `bin/tundra serve --offline`, for a profile that sets `"offline": true`, and
whenever one of `TUNDRA_OFFLINE`, `STRATA_OFFLINE`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` or
`DO_NOT_TRACK` is set to `1`.

## Behind a rate limit

GitHub allows a limited number of anonymous requests per hour. If you share a network with many users, set
`GITHUB_TOKEN` (or `GH_TOKEN`) to a personal token. Tundra sends it only to the GitHub API and never prints it.

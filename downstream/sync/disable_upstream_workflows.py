"""Check the local inventory and disable only the five inherited automations."""

import argparse
import json
import subprocess
from pathlib import Path

REPO = "alesha-pro/Tundra"
BLOCK = (
    "docker-images.yml",
    "intake.yml",
    "intel-runner.yml",
    "reopen.yml",
    "title-area.yml",
)
REVIEWED = {
    "ampere-spills.yml",
    "backends.yml",
    "check.yml",
    "docs.yml",
    "metal-build.yml",
    "nightly.yml",
    "scripts-test.yml",
    "snapshot.yml",
    "terminal-minimal-server.yml",
    "terminal-portable-monitor.yml",
    "tundra-ci.yml",
    "tundra-release.yml",
}
ROOT = Path(".github/workflows")


def inventory():
    files = {p.name for p in ROOT.iterdir() if p.suffix.lower() in (".yaml", ".yml")}
    missing = set(BLOCK) - files
    unknown = files - REVIEWED - set(BLOCK)
    if missing or unknown:
        raise SystemExit(
            f"Review workflows: missing={sorted(missing)} new={sorted(unknown)}"
        )


def pending(repo):
    data = json.loads(
        subprocess.check_output(
            ["gh", "api", f"repos/{repo}/actions/workflows?per_page=100"]
        )
    )
    if len(data["workflows"]) != data["total_count"]:
        raise SystemExit("Incomplete workflow inventory")
    active = []
    for name in BLOCK:
        rows = [w for w in data["workflows"] if w["path"] == (ROOT / name).as_posix()]
        if len(rows) != 1 or rows[0]["state"] not in ("active", "disabled_manually"):
            raise SystemExit(f"Missing, ambiguous or unexpected state: {name}")
        if rows[0]["state"] == "active":
            active.append(name)
    return active


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--repo", choices=(REPO,), default=REPO, help="confirm the target repository"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run", action="store_true", help="local inventory only (default)"
    )
    group.add_argument(
        "--check", action="store_true", help="verify remote state, read only"
    )
    group.add_argument(
        "--apply", action="store_true", help="disable on the independent project"
    )
    args = p.parse_args()
    inventory()
    if not (args.check or args.apply):
        print("Dry run:", args.repo, *BLOCK)
        return
    active = pending(args.repo)
    if args.apply and active:
        for name in active:
            subprocess.run(
                ["gh", "workflow", "disable", name, "--repo", args.repo], check=True
            )
        active = pending(args.repo)
    if active:
        raise SystemExit(f"Still enabled on {args.repo}: {active}")
    print(f"All five disabled on {args.repo}")


if __name__ == "__main__":
    main()

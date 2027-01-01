#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Publish or replace the rolling Tundra nightly GitHub pre-release with backup and verified rollback.
#
# Required environment:
#   GH_TOKEN        GitHub token with contents:write
#   GH_REPO         owner/repo (for example alesha-pro/Tundra)
#   GITHUB_SHA      40-char commit SHA for this nightly build
#   NIGHTLY_VERSION numeric nightly version (for example 0.3.0.20261231)
#
# Optional environment:
#   ASSETS_DIR      directory containing both geometry archives and SHA256SUMS (default: release-assets)
#   TAG             release tag name (default: nightly)

set -euo pipefail

TAG="${TAG:-nightly}"
ASSETS_DIR="${ASSETS_DIR:-release-assets}"

for var in GH_REPO GITHUB_SHA NIGHTLY_VERSION; do
  if [ -z "${!var:-}" ]; then
    echo "ERROR: required environment variable $var is unset or empty" >&2
    exit 2
  fi
done

ARCHIVE_Q4="tundra-${NIGHTLY_VERSION}-q4_lite-linux-x86_64-cuda12.8.tar.gz"
ARCHIVE_FN="tundra-${NIGHTLY_VERSION}-flash_next-linux-x86_64-cuda12.8.tar.gz"
EXPECTED_ASSETS="$(printf '%s\n%s\n%s\n' "$ARCHIVE_Q4" "$ARCHIVE_FN" "SHA256SUMS" | LC_ALL=C sort)"

for name in "$ARCHIVE_Q4" "$ARCHIVE_FN" "SHA256SUMS"; do
  if [ ! -f "$ASSETS_DIR/$name" ]; then
    echo "ERROR: missing required release asset $ASSETS_DIR/$name" >&2
    exit 1
  fi
done
(cd "$ASSETS_DIR" && sha256sum -c SHA256SUMS)

TITLE="Tundra Nightly (${NIGHTLY_VERSION})"
NOTES="Rolling nightly pre-release (${NIGHTLY_VERSION}) built from commit ${GITHUB_SHA} on $(date -u +%Y-%m-%d)."

sorted_remote_assets() {
  gh release view "$TAG" -R "$GH_REPO" --json assets --jq '.assets[].name' | LC_ALL=C sort
}

verify_tag_sha() {
  want="$1"
  got="$(gh api "repos/${GH_REPO}/git/ref/tags/${TAG}" --jq '.object.sha')"
  if [ "$got" != "$want" ]; then
    echo "ERROR: refs/tags/${TAG} points to ${got}, expected ${want}" >&2
    return 1
  fi
}

verify_asset_set() {
  want="$1"
  got="$(sorted_remote_assets)"
  if [ "$got" != "$want" ]; then
    echo "ERROR: release ${TAG} asset list mismatch" >&2
    echo "Expected:" >&2
    printf '%s\n' "$want" >&2
    echo "Actual:" >&2
    printf '%s\n' "$got" >&2
    return 1
  fi
}

# Inspect existing tag ref, distinguishing HTTP 404 from API/auth errors.
tag_err="$(mktemp)"
TAG_EXISTS=0
OLD_TAG_SHA=""
if tag_sha="$(gh api "repos/${GH_REPO}/git/ref/tags/${TAG}" --jq '.object.sha' 2>"$tag_err")"; then
  TAG_EXISTS=1
  OLD_TAG_SHA="$tag_sha"
elif grep -q "HTTP 404" "$tag_err"; then
  TAG_EXISTS=0
else
  cat "$tag_err" >&2
  rm -f "$tag_err"
  exit 1
fi
rm -f "$tag_err"

# Inspect existing release, distinguishing HTTP 404 from API/auth errors.
rel_err="$(mktemp)"
REL_EXISTS=0
if gh api "repos/${GH_REPO}/releases/tags/${TAG}" >/dev/null 2>"$rel_err"; then
  REL_EXISTS=1
elif grep -q "HTTP 404" "$rel_err"; then
  REL_EXISTS=0
else
  cat "$rel_err" >&2
  rm -f "$rel_err"
  exit 1
fi
rm -f "$rel_err"

PUBLISHED=0

if [ "$REL_EXISTS" -eq 0 ]; then
  # First-time creation: stage all assets in a draft release before exposing the tag and public prerelease.
  # On any failure (including ambiguous lost-response failures), re-query live GitHub state and reconcile
  # both release/draft and refs/tags/$TAG back to the preflight snapshot without swallowing cleanup errors.
  rollback_create() {
    rc=$?
    if [ "$PUBLISHED" -eq 1 ]; then
      return
    fi
    set +e
    echo "WARNING: nightly release creation failed (rc=$rc); reconciling remote state to preflight snapshot" >&2
    cleanup_ok=1

    # Re-query whether a draft or release for $TAG now exists on the server.
    rel_chk_err="$(mktemp)"
    if gh release view "$TAG" -R "$GH_REPO" --json isDraft >/dev/null 2>"$rel_chk_err"; then
      if ! gh release delete "$TAG" -R "$GH_REPO" --yes; then
        echo "ERROR: failed to delete staged release/draft ${TAG}" >&2
        cleanup_ok=0
      fi
      # Verify the release/draft is genuinely gone.
      rel_verify_err="$(mktemp)"
      if gh release view "$TAG" -R "$GH_REPO" --json isDraft >/dev/null 2>"$rel_verify_err"; then
        echo "ERROR: staged release/draft ${TAG} still exists after deletion" >&2
        cleanup_ok=0
      elif ! grep -Eqi "not found|HTTP 404" "$rel_verify_err"; then
        echo "ERROR: unable to verify deletion of release/draft ${TAG}:" >&2
        cat "$rel_verify_err" >&2
        cleanup_ok=0
      fi
      rm -f "$rel_verify_err"
    elif ! grep -Eqi "not found|HTTP 404" "$rel_chk_err"; then
      echo "ERROR: unable to inspect release/draft ${TAG} during rollback:" >&2
      cat "$rel_chk_err" >&2
      cleanup_ok=0
    fi
    rm -f "$rel_chk_err"

    # Re-query refs/tags/$TAG and reconcile to preflight TAG_EXISTS / OLD_TAG_SHA.
    ref_chk_err="$(mktemp)"
    if cur_sha="$(gh api "repos/${GH_REPO}/git/ref/tags/${TAG}" --jq '.object.sha' 2>"$ref_chk_err")"; then
      if [ "$TAG_EXISTS" -eq 0 ]; then
        if ! gh api -X DELETE "repos/${GH_REPO}/git/refs/tags/${TAG}" >/dev/null; then
          echo "ERROR: failed to delete orphan ref refs/tags/${TAG}" >&2
          cleanup_ok=0
        else
          ref_verify_err="$(mktemp)"
          if gh api "repos/${GH_REPO}/git/ref/tags/${TAG}" >/dev/null 2>"$ref_verify_err"; then
            echo "ERROR: orphan ref refs/tags/${TAG} still exists after deletion" >&2
            cleanup_ok=0
          elif ! grep -q "HTTP 404" "$ref_verify_err"; then
            echo "ERROR: unable to verify deletion of refs/tags/${TAG}:" >&2
            cat "$ref_verify_err" >&2
            cleanup_ok=0
          fi
          rm -f "$ref_verify_err"
        fi
      elif [ "$cur_sha" != "$OLD_TAG_SHA" ]; then
        if ! gh api -X PATCH "repos/${GH_REPO}/git/refs/tags/${TAG}" -f sha="$OLD_TAG_SHA" -F force=true >/dev/null; then
          echo "ERROR: failed to restore refs/tags/${TAG} to ${OLD_TAG_SHA}" >&2
          cleanup_ok=0
        else
          verify_tag_sha "$OLD_TAG_SHA" || cleanup_ok=0
        fi
      fi
    elif grep -q "HTTP 404" "$ref_chk_err"; then
      if [ "$TAG_EXISTS" -eq 1 ] && [ -n "$OLD_TAG_SHA" ]; then
        if ! gh api -X POST "repos/${GH_REPO}/git/refs" -f ref="refs/tags/${TAG}" -f sha="$OLD_TAG_SHA" >/dev/null; then
          echo "ERROR: failed to recreate pre-existing refs/tags/${TAG} at ${OLD_TAG_SHA}" >&2
          cleanup_ok=0
        else
          verify_tag_sha "$OLD_TAG_SHA" || cleanup_ok=0
        fi
      fi
    else
      echo "ERROR: unable to inspect refs/tags/${TAG} during rollback:" >&2
      cat "$ref_chk_err" >&2
      cleanup_ok=0
    fi
    rm -f "$ref_chk_err"

    if [ "$cleanup_ok" -ne 1 ]; then
      echo "ERROR: initial nightly creation rollback reported errors; manual check of ${TAG} is required" >&2
    else
      echo "Rollback verified: initial nightly creation reconciled to preflight state." >&2
    fi
    exit "$rc"
  }
  trap rollback_create EXIT

  gh release create "$TAG" -R "$GH_REPO" --draft --prerelease --target "$GITHUB_SHA" --title "$TITLE" --notes "$NOTES"
  gh release upload "$TAG" -R "$GH_REPO" \
    "$ASSETS_DIR/$ARCHIVE_Q4" "$ASSETS_DIR/$ARCHIVE_FN" "$ASSETS_DIR/SHA256SUMS" --clobber
  verify_asset_set "$EXPECTED_ASSETS"

  if [ "$TAG_EXISTS" -eq 1 ]; then
    gh api -X PATCH "repos/${GH_REPO}/git/refs/tags/${TAG}" -f sha="$GITHUB_SHA" -F force=true >/dev/null
  else
    gh api -X POST "repos/${GH_REPO}/git/refs" -f ref="refs/tags/${TAG}" -f sha="$GITHUB_SHA" >/dev/null
  fi
  verify_tag_sha "$GITHUB_SHA"

  gh release edit "$TAG" -R "$GH_REPO" --draft=false --prerelease --target "$GITHUB_SHA" --title "$TITLE" --notes "$NOTES"
  verify_tag_sha "$GITHUB_SHA"
  verify_asset_set "$EXPECTED_ASSETS"
  PUBLISHED=1
  exit 0
fi

# Existing release replacement: back up prior ref, metadata, and every asset before any remote mutation.
if [ "$TAG_EXISTS" -ne 1 ] || [ -z "$OLD_TAG_SHA" ]; then
  echo "ERROR: release ${TAG} exists without a readable refs/tags/${TAG} SHA" >&2
  exit 1
fi

OLD_TITLE="$(gh release view "$TAG" -R "$GH_REPO" --json name --jq '.name')"
OLD_NOTES="$(gh release view "$TAG" -R "$GH_REPO" --json body --jq '.body')"
OLD_ASSETS="$(sorted_remote_assets)"
BACKUP_DIR="$(mktemp -d)"

if [ -n "$OLD_ASSETS" ]; then
  gh release download "$TAG" -R "$GH_REPO" -D "$BACKUP_DIR"
  while IFS= read -r old; do
    [ -n "$old" ] || continue
    if [ ! -f "$BACKUP_DIR/$old" ]; then
      echo "ERROR: backup did not download existing asset $old" >&2
      rm -rf "$BACKUP_DIR"
      exit 1
    fi
  done <<< "$OLD_ASSETS"
fi

rollback_update() {
  rc=$?
  if [ "$PUBLISHED" -eq 1 ]; then
    rm -rf "$BACKUP_DIR"
    return
  fi
  set +e
  echo "WARNING: nightly release update failed (rc=$rc); rolling back to ${OLD_TAG_SHA}" >&2
  rb_ok=1
  if cur_assets="$(sorted_remote_assets)"; then
    if [ -n "$cur_assets" ]; then
      while IFS= read -r cur; do
        [ -n "$cur" ] || continue
        if ! printf '%s\n' "$OLD_ASSETS" | grep -Fxq "$cur"; then
          gh release delete-asset "$TAG" "$cur" -R "$GH_REPO" --yes || rb_ok=0
        fi
      done <<< "$cur_assets"
    fi
  else
    echo "ERROR: unable to list current assets during rollback" >&2
    rb_ok=0
  fi
  if [ -n "$OLD_ASSETS" ]; then
    while IFS= read -r old; do
      [ -n "$old" ] || continue
      if [ -f "$BACKUP_DIR/$old" ]; then
        gh release upload "$TAG" -R "$GH_REPO" "$BACKUP_DIR/$old" --clobber || rb_ok=0
      fi
    done <<< "$OLD_ASSETS"
  fi
  gh api -X PATCH "repos/${GH_REPO}/git/refs/tags/${TAG}" -f sha="$OLD_TAG_SHA" -F force=true >/dev/null || rb_ok=0
  gh release edit "$TAG" -R "$GH_REPO" --prerelease --target "$OLD_TAG_SHA" --title "$OLD_TITLE" --notes "$OLD_NOTES" || rb_ok=0
  verify_tag_sha "$OLD_TAG_SHA" || rb_ok=0
  verify_asset_set "$OLD_ASSETS" || rb_ok=0
  rm -rf "$BACKUP_DIR"
  if [ "$rb_ok" -ne 1 ]; then
    echo "ERROR: rollback verification reported errors; manual check of release ${TAG} is required" >&2
  else
    echo "Rollback verified: release ${TAG} restored to ${OLD_TAG_SHA} with previous assets." >&2
  fi
  exit "$rc"
}
trap rollback_update EXIT

# Upload new archives and SHA256SUMS, then retire superseded assets BEFORE moving refs/tags/nightly.
gh release upload "$TAG" -R "$GH_REPO" "$ASSETS_DIR/$ARCHIVE_Q4" "$ASSETS_DIR/$ARCHIVE_FN" --clobber
gh release upload "$TAG" -R "$GH_REPO" "$ASSETS_DIR/SHA256SUMS" --clobber

if [ -n "$OLD_ASSETS" ]; then
  while IFS= read -r old; do
    [ -n "$old" ] || continue
    if [ ! -f "$ASSETS_DIR/$old" ]; then
      gh release delete-asset "$TAG" "$old" -R "$GH_REPO" --yes
    fi
  done <<< "$OLD_ASSETS"
fi

verify_asset_set "$EXPECTED_ASSETS"

gh api -X PATCH "repos/${GH_REPO}/git/refs/tags/${TAG}" -f sha="$GITHUB_SHA" -F force=true >/dev/null
verify_tag_sha "$GITHUB_SHA"

gh release edit "$TAG" -R "$GH_REPO" --prerelease --target "$GITHUB_SHA" --title "$TITLE" --notes "$NOTES"
verify_tag_sha "$GITHUB_SHA"
verify_asset_set "$EXPECTED_ASSETS"
PUBLISHED=1

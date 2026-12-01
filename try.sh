#!/bin/sh
# A repeatable demo of the published release. No shell profile changes or uploads.
set -eu

MODE=model
case "${1:-}" in
    '') ;;
    --gpu-only) MODE=gpu ;;
    --help|-h)
        cat <<'HELP'
Usage: sh try.sh [--gpu-only]

Default: download and verify roton v0.6.0 and Qwen3-0.6B Q4_K_M
(about 397 MB), then generate one answer. --gpu-only runs the built-in
kernel benchmark without model weights (release archive: about 360 KB).

Requires an Apple Silicon Mac. No Rust, Python or Xcode installation.
Files and last-run.txt stay in ~/Library/Caches/roton/demo/v0.6.0.
Set ROTON_DEMO_DIR to an absolute path to use a different directory.
Verified cached files are reused; nothing is uploaded or added to PATH.
HELP
        exit 0 ;;
    *) printf 'Unknown option: %s\nUse --help or --gpu-only.\n' "$1" >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { printf 'Expected at most one option.\n' >&2; exit 2; }

fail() {
    printf '\nDemo stopped: %s\n' "$*" >&2
    printf 'First-run help: https://github.com/chainhelen/roton/issues/new?template=first-run.yml\n' >&2
    exit 1
}

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] ||
    fail 'Requires macOS on Apple Silicon (arm64). No files downloaded.'
for tool in curl shasum tar mktemp; do
    command -v "$tool" >/dev/null 2>&1 || fail "Required command is missing: $tool"
done

VERSION=v0.6.0
ARCHIVE_SHA=094ba70c9e759f2eea8578f74a83678bd68932311c4a82ee8145e78b73914755
BINARY_SHA=ca946f29259a96f422090e534156e2870386b34f56affc6672e6665b869ab152
MODEL_SHA=ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
MODEL_NAME=Qwen3-0.6B-Q4_K_M.gguf
MODEL_REV=50968a4468ef4233ed78cd7c3de230dd1d61a56b
CACHE=${ROTON_DEMO_DIR:-$HOME/Library/Caches/roton/demo/$VERSION}
case "$CACHE" in /*) ;; *) fail 'ROTON_DEMO_DIR must be an absolute path.' ;; esac
mkdir -p "$CACHE"
CACHE=$(cd "$CACHE" && pwd -P)
BIN=$CACHE/roton
MODEL=$CACHE/$MODEL_NAME
REPORT=$CACHE/last-run.txt
LOCK=$CACHE/.demo-lock
mkdir "$LOCK" 2>/dev/null || fail "Another demo may be using $CACHE. If it was interrupted, remove the empty .demo-lock directory and retry."
STAGE=
cleanup() {
    [ -z "$STAGE" ] || rm -rf "$STAGE"
    rmdir "$LOCK" 2>/dev/null || :
}
trap cleanup 0
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
STAGE=$(mktemp -d "$CACHE/.download.XXXXXX")

matches() {
    [ -f "$1" ] || return 1
    actual=$(shasum -a 256 "$1") || return 1
    [ "${actual%% *}" = "$2" ]
}
download() {
    curl -fL --retry 2 --connect-timeout 20 --speed-limit 1024 --speed-time 30 \
        "$1" -o "$2" || fail 'Download failed. Retry the same command; verified cached files are kept.'
}
quote() {
    printf "'"
    printf '%s' "$1" | sed "s/'/'\\\\''/g"
    printf "'"
}

printf 'roton %s demo | Apple Silicon | %s\n' "$VERSION" "$MODE"
printf 'Cache: %s\n' "$CACHE"
if matches "$BIN" "$BINARY_SHA"; then
    printf '[1/3] Using verified cached roton.\n'
else
    printf '[1/3] Downloading release (about 360 KB)...\n'
    download "https://github.com/chainhelen/roton/releases/download/$VERSION/roton-macos-arm64.tar.gz" "$STAGE/release.tar.gz"
    matches "$STAGE/release.tar.gz" "$ARCHIVE_SHA" || fail 'Release checksum mismatch. No downloaded program was run.'
    tar -xzf "$STAGE/release.tar.gz" -C "$STAGE" roton
    matches "$STAGE/roton" "$BINARY_SHA" || fail 'Binary checksum mismatch. No downloaded program was run.'
    chmod 755 "$STAGE/roton"
    mv -f "$STAGE/roton" "$BIN"
fi

printf 'roton demo %s\nUTC: %s\nMode: %s\nBinary SHA256: %s\nmacOS: %s\n' \
    "$VERSION" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$MODE" "$BINARY_SHA" "$(sw_vers -productVersion)" > "$REPORT"
if "$BIN" info > "$STAGE/info.txt" 2>&1; then
    cat "$STAGE/info.txt"
    cat "$STAGE/info.txt" >> "$REPORT"
else
    cat "$STAGE/info.txt" >&2
    cat "$STAGE/info.txt" >> "$REPORT"
    fail "GPU detection failed. Local report: $REPORT"
fi

if [ "$MODE" = model ]; then
    if matches "$MODEL" "$MODEL_SHA"; then
        printf '[2/3] Using verified cached %s.\n' "$MODEL_NAME"
    else
        printf '[2/3] Downloading %s (about 397 MB, cached for reuse)...\n' "$MODEL_NAME"
        download "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/$MODEL_REV/$MODEL_NAME" "$STAGE/model.gguf"
        matches "$STAGE/model.gguf" "$MODEL_SHA" || fail 'Model checksum mismatch. Retry to download a fresh copy.'
        mv -f "$STAGE/model.gguf" "$MODEL"
    fi
    PROMPT='Reply with one sentence explaining what a GPU does. /no_think'
    printf '\nModel: %s\nModel revision: %s\nModel SHA256: %s\n' "$MODEL_NAME" "$MODEL_REV" "$MODEL_SHA" >> "$REPORT"
    printf 'Command: roton run MODEL "%s" --chat --temp 0 --max-tokens 128 --max-ctx 512 --prefill-batch 64\n' "$PROMPT" >> "$REPORT"
    printf '[3/3] Asking: %s\n\n' "$PROMPT"
    status=0
    "$BIN" run "$MODEL" "$PROMPT" --chat --temp 0 --max-tokens 128 --max-ctx 512 \
        --prefill-batch 64 > "$STAGE/output.txt" 2> "$STAGE/stats.txt" || status=$?
else
    printf '[2/3] No model download needed.\n[3/3] Running GPU kernels...\n\n'
    printf '\nCommand: roton bench 2048 2048 2048\n' >> "$REPORT"
    status=0
    "$BIN" bench 2048 2048 2048 > "$STAGE/output.txt" 2> "$STAGE/stats.txt" || status=$?
fi
cat "$STAGE/output.txt"
cat "$STAGE/stats.txt" >&2
printf '\nOutput:\n' >> "$REPORT"
cat "$STAGE/output.txt" >> "$REPORT"
printf '\nDiagnostics:\n' >> "$REPORT"
cat "$STAGE/stats.txt" >> "$REPORT"
printf '\nExit status: %s\n' "$status" >> "$REPORT"
[ "$status" -eq 0 ] || fail "The command exited with status $status. Local report: $REPORT"
[ -s "$STAGE/output.txt" ] || fail "The command returned no output. Local report: $REPORT"

printf '\nDemo complete. Local report (nothing uploaded): %s\n' "$REPORT"
if [ "$MODE" = model ]; then
    printf '\nContinue chatting:\n  '
    quote "$BIN"
    printf ' chat '
    quote "$MODEL"
    printf ' --prefill-batch 64\n'
else
    printf '\nThese are kernel timings, not model tokens/second.\n'
fi
printf '\nShare a result or blocker (review the local report first):\n  https://github.com/chainhelen/roton/issues/new?template=first-run.yml\n'

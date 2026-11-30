#!/bin/sh
set -eu

REPO="chainhelen/roton"
VERSION="${ROTON_VERSION:-latest}"
INSTALL_DIR="${ROTON_INSTALL_DIR:-$HOME/.local/bin}"

OS=$(uname -s)
ARCH=$(uname -m)
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
    printf 'error: roton prebuilt binaries require macOS on Apple Silicon (Darwin arm64), got %s %s\n' "$OS" "$ARCH" >&2
    exit 1
fi

if [ "$VERSION" = "latest" ]; then
    BASE_URL="https://github.com/$REPO/releases/latest/download"
else
    BASE_URL="https://github.com/$REPO/releases/download/$VERSION"
fi

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

printf 'Downloading roton (%s) for macOS arm64...\n' "$VERSION"
curl -fsSL "$BASE_URL/roton-macos-arm64.tar.gz" -o "$TMP_DIR/roton-macos-arm64.tar.gz"
curl -fsSL "$BASE_URL/SHA256SUMS" -o "$TMP_DIR/SHA256SUMS"

(cd "$TMP_DIR" && shasum -a 256 -c SHA256SUMS)
tar -xzf "$TMP_DIR/roton-macos-arm64.tar.gz" -C "$TMP_DIR"

mkdir -p "$INSTALL_DIR"
mv "$TMP_DIR/roton" "$INSTALL_DIR/roton"
chmod +x "$INSTALL_DIR/roton"

printf 'Installed roton to %s/roton\n' "$INSTALL_DIR"
"$INSTALL_DIR/roton" info || true

case ":${PATH:-}:" in
    *":$INSTALL_DIR:"*) ;;
    *)
        printf '\nAdd to your shell PATH:\n  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
        ;;
esac

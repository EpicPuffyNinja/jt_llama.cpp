#!/usr/bin/env bash
# Install (or uninstall) jt-dvfsd as a systemd background service on Linux.
#
# Usage:
#   sudo bash scripts/install-jt-dvfsd.sh                  # auto-detect AMD or NVIDIA
#   sudo bash scripts/install-jt-dvfsd.sh --amd-mclk 3     # pass extra flags to jt-dvfsd.py
#   sudo bash scripts/install-jt-dvfsd.sh --uninstall

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_SCRIPT="${SCRIPT_DIR}/jt-dvfsd.py"
BIN_PATH="/usr/local/bin/jt-dvfsd.py"
UNIT_PATH="/etc/systemd/system/jt-dvfsd.service"

if [[ "${EUID}" -ne 0 ]]; then
    echo "Run as root: sudo bash $0 $*" >&2
    exit 1
fi

if [[ "${1:-}" == "--uninstall" ]]; then
    systemctl disable --now jt-dvfsd.service 2>/dev/null || true
    rm -f "${UNIT_PATH}" "${BIN_PATH}"
    systemctl daemon-reload
    echo "Uninstalled jt-dvfsd.service"
    exit 0
fi

if [[ ! -f "${SRC_SCRIPT}" ]]; then
    echo "Missing ${SRC_SCRIPT}" >&2
    exit 1
fi

# quick sanity check before touching systemd
python3 "${SRC_SCRIPT}" --self-test

install -m 0755 "${SRC_SCRIPT}" "${BIN_PATH}"

EXTRA_ARGS=""
if [[ $# -gt 0 ]]; then
    printf -v EXTRA_ARGS " %q" "$@"
fi

cat > "${UNIT_PATH}" <<EOF
[Unit]
Description=jt-dvfsd GPU DVFS Daemon
After=multi-user.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 ${BIN_PATH}${EXTRA_ARGS}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now jt-dvfsd.service
sleep 1
systemctl --no-pager --full status jt-dvfsd.service || true
echo ""
echo "Logs: journalctl -u jt-dvfsd.service -f"
echo "Stop during manual DVFS benchmarks: sudo systemctl stop jt-dvfsd.service"

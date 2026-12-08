#!/usr/bin/env bash
# 交付前自测入口：依次运行分块核对自测（app/selfcheck.py）与
# 批量强制对齐自测（app/batch_selfcheck.py）的全部断言。
# 优先使用项目 venv；不存在时用当前 python3（需已安装 torch/fastapi/httpx）。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY="${PYTHON:-}"
if [ -z "${PY}" ]; then
  if [ -x /tmp/ctc-venv/bin/python ]; then
    PY=/tmp/ctc-venv/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PY=python3
  else
    echo "no python interpreter found" >&2
    exit 2
  fi
fi

echo "Using interpreter: ${PY}"
echo "==================== 1/2 分块 CTC 核对自测 ===================="
"${PY}" -m app.selfcheck "$@"
echo "==================== 2/2 批量 CTC 强制对齐自测 ================"
"${PY}" -m app.batch_selfcheck "$@"

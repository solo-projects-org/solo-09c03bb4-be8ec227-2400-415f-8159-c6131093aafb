#!/usr/bin/env bash
# 一键发送批量 CTC 强制对齐三个样例并打印关键结论。
# 用法：./examples/send_batch_examples.sh [BASE_URL]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE="${1:-http://localhost:8000}"
PY="$(command -v python3 || true)"

post() {
  local file="$1"
  echo "== POST ${BASE}/align/batch  <- examples/${file}"
  local body
  body="$(curl -sS -X POST "${BASE}/align/batch" \
      -H 'Content-Type: application/json' --data-binary "@examples/${file}")"
  if [ -n "${PY}" ]; then
    printf '%s' "${body}" | "${PY}" -c '
import json, sys
r = json.load(sys.stdin)
s = r["batch_summary"]
print("  head_forward_calls =", s["head_forward_calls"],
      "| single_forward_batched =", s["single_forward_batched"],
      "| recomputed_frames =", s["recomputed_alignment_frames"],
      "| acoustic_peak_B =", s["acoustic_output_peak_bytes"],
      "| alignment_peak_B =", s["alignment_peak_bytes"])
for item in r["results"]:
    if item["legal_alignment"]:
        print("  -", item["recording_id"], "logp =", item["log_probability"],
              "intervals =", [(iv["label"], iv["start_frame"], iv["end_frame"])
                              for iv in item["target_intervals"]])
    else:
        print("  -", item["recording_id"], "ILLEGAL:", item["reason"])
'
  else
    echo "${body}"
  fi
}

post batch_align_basic.json
post batch_align_long.json
post batch_align_illegal.json

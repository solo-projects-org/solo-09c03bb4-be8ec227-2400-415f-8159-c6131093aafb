#!/usr/bin/env python3
"""生成批量 CTC 强制对齐的三个交付样例（确定性，可重复运行）。

输出（均在 examples/ 下）：
  - ``batch_align_basic.json``    合批样例：两条可对齐录音，合计 58 ≤ 64 有效帧
                                  → 声学头只前向一次；含重字、块尾补齐。
  - ``batch_align_long.json``     长录音样例：两条录音分别 200 / 70 有效帧
                                  （>64），逐窗 ≤64 帧前向 + 检查点回溯。
  - ``batch_align_illegal.json``  非法对齐请求：4 条录音中 1 条无合法路径
                                  （重字帧数不足），只报该条原因，其余照算。

用法（在 /workspace 下）：
    /tmp/ctc-venv/bin/python scripts/make_batch_examples.py
"""
from __future__ import annotations

import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX_DIR = os.path.join(ROOT, "examples")
_DT = torch.float64


def make_head(V: int, D: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    W = torch.randn(V, D, generator=g, dtype=_DT) * 0.35
    b = torch.randn(V, generator=g, dtype=_DT) * 0.15
    return W, b


def make_chunk(rec_id: str, ci: int, rows: int, valid: int, D: int, seed: int) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    feats = torch.randn(rows, D, generator=g, dtype=_DT)
    if valid < rows:
        feats[valid:] = 0.0
    return {"name": f"{rec_id}-chunk{ci}", "features": feats.tolist(),
            "valid_frames": valid}


def make_rec(rec_id: str, targets: list[int], plan: list[tuple[int, int]],
             D: int, seed_base: int) -> dict:
    chunks = [make_chunk(rec_id, ci, rows, valid, D, seed_base + ci)
              for ci, (rows, valid) in enumerate(plan)]
    return {"recording_id": rec_id, "targets": targets, "chunks": chunks}


def write(path: str, req: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(req, f, ensure_ascii=False, indent=2)
    print("wrote", path, f"({os.path.getsize(path)} bytes)")


def main() -> None:
    os.makedirs(EX_DIR, exist_ok=True)

    # 共用声学头（D=5, V=9），与自测同口径
    D, V = 5, 9
    W, b = make_head(V, D, seed=20261208)
    head_block = {"weight": W.tolist(), "bias": b.tolist()}

    # 1) 合批样例：2 条可对齐录音，有效帧 30 + 28 = 58 <= 64 → 单次前向
    basic = {
        "description": (
            "合批样例：两条可对齐录音（28+30=58 个有效帧，≤64），声学头只前向一次；"
            "rec-batch-a 含重字 [1,2,1] 跨块、rec-batch-b 含相邻重字 [3,3]（须空白隔开），"
            "各块带块尾补齐，补齐帧不参与。按录音号返回最大概率路径对数概率与"
            "左闭右开有效帧区间，重字分别成段。"
        ),
        "blank": 0,
        "precision": "float64",
        "head": head_block,
        "recordings": [
            make_rec("rec-batch-a", [1, 2, 1],
                     [(16, 14), (18, 14)], D, seed_base=1010),   # 28 有效 + 6 补齐
            make_rec("rec-batch-b", [3, 3],
                     [(20, 18), (16, 12)], D, seed_base=2020),   # 30 有效 + 6 补齐
        ],
    }
    write(os.path.join(EX_DIR, "batch_align_basic.json"), basic)

    # 2) 长录音样例：2 条均超过 64 帧 → 多窗口前向 + 回溯重算
    long = {
        "description": (
            "长录音样例：rec-long-a 有 200 个有效帧（4 个窗口 64+64+64+8），"
            "rec-long-b 有 70 个有效帧（64+6）。声学头每次前向至多 64 有效帧，"
            "前向只留窗口边界检查点，回溯期逐窗重算；报告前向次数与重算对齐帧数。"
        ),
        "blank": 0,
        "precision": "float64",
        "head": head_block,
        "recordings": [
            make_rec("rec-long-a", [1, 2, 3, 2, 1],
                     [(110, 100), (102, 100)], D, seed_base=3010),  # 200 有效
            make_rec("rec-long-b", [4, 4],
                     [(72, 70)], D, seed_base=3020),                  # 70 有效
        ],
    }
    write(os.path.join(EX_DIR, "batch_align_long.json"), long)

    # 3) 非法对齐请求：3 条录音中 1 条重字帧数不足，其余两条正常且合批一次
    illegal = {
        "description": (
            "非法对齐样例：3 条录音共用声学头；rec-ill-c 的 targets=[6,6] 至少需 3 个"
            "有效帧（重字须空白隔开），实际只有 2 个，无合法路径，只回报该条原因；"
            "另外两条合法录音合计 58 ≤64 个有效帧，声学头仍只前向一次，照常返回"
            "分数与区间。"
        ),
        "blank": 0,
        "precision": "float64",
        "head": head_block,
        "recordings": [
            make_rec("rec-ok-a", [1, 2, 1], [(16, 14), (18, 14)], D, seed_base=4010),
            make_rec("rec-ok-b", [3, 3], [(20, 18), (16, 12)], D, seed_base=4020),
            make_rec("rec-ill-c", [6, 6], [(2, 1), (2, 1)], D, seed_base=4030),
        ],
    }
    write(os.path.join(EX_DIR, "batch_align_illegal.json"), illegal)


if __name__ == "__main__":
    sys.exit(main())

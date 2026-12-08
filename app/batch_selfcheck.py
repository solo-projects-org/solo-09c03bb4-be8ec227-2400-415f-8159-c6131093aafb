#!/usr/bin/env python3
"""批量 CTC 强制对齐交付自测（float64，全程 CPU）。

运行（在 /workspace 下，使用项目 venv）：
    /tmp/ctc-venv/bin/python -m app.batch_selfcheck
    /tmp/ctc-venv/bin/python -m app.batch_selfcheck --write-expected

覆盖：
  1. 流式（≤64 帧/窗前向 + 检查点回溯）与整段 Viterbi 参考：分数绝对差 ≤1e-6
     （float64 实测逐位相等）、目标区间完全一致；含单标签、最小帧数、重字、
     三重重复、多块切分、长录音（T>64、T=4096）；
  2. 切块/补齐内容/录音顺序不变性（按录音号结果照旧）；
  3. 双录音合批：恰两条可对齐且合计 ≤64 有效帧时声学头只前向一次；
     其余情形（>64、3/4 条、含非法录音判定）前向次数逐窗核对；
  4. 受限推理：每次前向 ≤64 有效帧（引擎内断言）、声学输出峰值与对齐状态
     峰值（对齐口径 ≤128 KiB）、重算对齐帧数公式核对；
  5. 无合法路径：只报该条原因，其余录音照算；请求结构错误 HTTP 400；
  6. FastAPI TestClient 端到端。
"""
from __future__ import annotations

import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from app.batch_align import (
    ALIGNMENT_BUDGET_BYTES,
    MAX_FORWARD_FRAMES,
    MAX_LABELS_PER_REC,
    MAX_RECORDINGS,
    MAX_VALID_FRAMES_PER_REC,
    HeadSpec,
    align_recording,
    normalize_batch_request,
    reference_full_viterbi_path,
    run_batch_alignment,
)
from app.ctc_chunk import RequestShapeError

EX_DIR = os.path.join(ROOT, "examples")
FAILURES: list[str] = []
CHECKS = 0
_DT = torch.float64


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(f"{name}: {detail}")


# ---------------------------------------------------------------------------
# 构造工具
# ---------------------------------------------------------------------------
def make_head(D: int, V: int, seed: int) -> HeadSpec:
    g = torch.Generator(device="cpu").manual_seed(seed)
    W = torch.randn(V, D, generator=g, dtype=_DT) * 0.35
    b = torch.randn(V, generator=g, dtype=_DT) * 0.15
    return HeadSpec(weight=W, bias=b, provided=True, seed=seed)


def head_dict(head: HeadSpec) -> dict:
    return {"weight": head.weight.tolist(), "bias": head.bias.tolist()}


def make_recording(rec_id: str, seed: int, targets: list[int], counts: list[int],
                   pads: list[int] | None = None, D: int = 4,
                   pad_value: float = 0.0) -> dict:
    """按 (有效帧 counts, 块尾补齐 pads) 构造一条录音的原始请求块。"""
    pads = pads or [0] * len(counts)
    g = torch.Generator(device="cpu").manual_seed(seed)
    chunks = []
    for ci, (n, pad) in enumerate(zip(counts, pads)):
        f = torch.randn(n + pad, D, generator=g, dtype=_DT)
        if pad:
            f[n:] = pad_value
        chunks.append({"name": f"{rec_id}-chunk{ci}",
                       "features": f.tolist(), "valid_frames": n})
    return {"recording_id": rec_id, "targets": targets, "chunks": chunks}


def split_counts(total: int, k: int, seed: int) -> list[int]:
    """把 total 帧确定性地切成 k 个正整数块。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    cuts = sorted(int(x) for x in torch.randperm(total - 1, generator=g)[:k - 1])
    counts = []
    prev = 0
    for c in cuts:
        counts.append(c + 1 - prev)
        prev = c + 1
    counts.append(total - prev)
    assert sum(counts) == total and all(c > 0 for c in counts)
    return counts


def payload(head: HeadSpec, recs: list[dict]) -> dict:
    return {"blank": 0, "precision": "float64", "head": head_dict(head),
            "recordings": recs}


def result_by_id(resp: dict, rec_id: str) -> dict:
    return next(r for r in resp["results"] if r["recording_id"] == rec_id)


# ---------------------------------------------------------------------------
# 1. 流式 vs 整段 Viterbi 参考
# ---------------------------------------------------------------------------
def check_vs_reference(name: str, head: HeadSpec, rec_json: dict,
                       tol: float = 1e-6) -> dict:
    head2, recs = normalize_batch_request(copy.deepcopy(payload(head, [rec_json])))
    rec = recs[0]
    out = align_recording(rec, head2)
    ref_score, ref_path, ref_iv = reference_full_viterbi_path(rec, head2)
    check(f"{name} legal", out.legal, out.reason or "")
    if not out.legal:
        return {}
    d = abs(out.score - ref_score)
    check(f"{name} score vs full Viterbi <=1e-6", d <= tol,
          f"stream={out.score!r} ref={ref_score!r} diff={d:.3e}")
    check(f"{name} intervals identical", out.intervals == ref_iv,
          f"stream={out.intervals} ref={ref_iv}")
    # 完整展开状态路径逐帧一致（固定同分规则；能抓住窗口边界回溯错位）
    check(f"{name} full state path identical", out.path_states == ref_path,
          f"mismatch frames={[t for t in range(len(ref_path)) if out.path_states[t] != ref_path[t]][:8]}")
    # 区间结构性质
    T = out.total_valid_frames
    prev_end = 0
    for iv in out.intervals:
        check_iv = 0 <= iv["start_frame"] < iv["end_frame"] <= T
        check(f"{name} interval[{iv['target_position']}] well-formed", check_iv, str(iv))
        check(f"{name} interval[{iv['target_position']}] ordered",
              iv["start_frame"] >= prev_end, str(iv))
        prev_end = iv["end_frame"]
    # 前向覆盖不超过 64 有效帧
    check(f"{name} windows <=64 frames",
          all(w <= MAX_FORWARD_FRAMES for w in out.window_valid_frames),
          str(out.window_valid_frames))
    # 对齐状态峰值在 128 KiB 预算内
    check(f"{name} alignment peak <=128KiB",
          out.alignment_peak_bytes <= ALIGNMENT_BUDGET_BYTES,
          f"{out.alignment_peak_bytes} B")
    check(f"{name} acoustic peak >0", out.acoustic_peak_bytes > 0)
    # 前向次数 / 重算帧数公式：单窗口保留输出（calls=1, 重算=0）；
    # 多窗口前向 W 次 + 回溯重算全部 W 窗 = 2W 次，重算帧数 = T
    n_win = len(out.window_valid_frames)
    exp_calls = 1 if n_win == 1 else 2 * n_win
    check(f"{name} head calls formula", out.head_forward_calls == exp_calls,
          f"{out.head_forward_calls} vs {exp_calls}")
    exp_recomp = 0 if n_win == 1 else T
    check(f"{name} recomputed frames formula",
          out.recomputed_alignment_frames == exp_recomp,
          f"{out.recomputed_alignment_frames} vs {exp_recomp}")
    return {"score": out.score, "intervals": out.intervals}


def main() -> int:
    write_expected = "--write-expected" in sys.argv
    torch.set_num_threads(4)

    head = make_head(D=5, V=9, seed=20261208)

    # 1) 构造/边界用例 ------------------------------------------------------
    cases = [
        ("single-label-T1", [1], [1], [0]),
        ("distinct-pair-min-T2", [1, 2], [2], [0]),
        ("repeat-pair-min-T3", [2, 2], [3], [1]),
        ("repeat-pair-split-1+2", [3, 3], [1, 2], [1, 0]),
        ("triple-repeat-min-T5", [7, 7, 7], [3, 2], [0, 2]),
        ("aba-cross-chunks", [1, 2, 1], [2, 3, 2], [1, 0, 1]),
        ("double-repeat-pairs", [1, 1, 2, 2], [3, 3], [0, 2]),
        ("repeat-many-chunks", [4, 4, 5, 5, 4], [3, 3, 3, 3], [0, 2, 0, 1]),
        ("exactly-64-frames-single-window", [1, 2, 3, 2, 1], [64], [3]),
        ("65-frames-two-windows", [1, 2, 3, 2, 1], [40, 25], [2, 0]),
    ]
    refs: dict[str, dict] = {}
    for ci, (name, targets, counts, pads) in enumerate(cases):
        rec = make_recording(f"rec-{name}", 100 + ci, targets, counts, pads, D=5)
        refs[name] = check_vs_reference(name, head, rec)

    # 2) seeded 随机用例（含跨 64 帧边界的多窗录音） -----------------------
    g = torch.Generator().manual_seed(987654)
    for ci in range(14):
        L = int(torch.randint(1, 9, (1,), generator=g).item())
        V = int(torch.randint(max(L, 3) + 2, 12, (1,), generator=g).item())
        h = make_head(D=int(torch.randint(3, 9, (1,), generator=g).item()),
                      V=V, seed=700 + ci)
        targets = [int(torch.randint(1, V, (1,), generator=g).item()) for _ in range(L)]
        T = int(torch.randint(1, 220, (1,), generator=g).item())
        min_t = L + sum(1 for a, b in zip(targets, targets[1:]) if a == b)
        T = max(T, min_t)
        k = int(torch.randint(1, 5, (1,), generator=g).item())
        counts = split_counts(T, min(k, T), seed=800 + ci)
        pads = [int(torch.randint(0, 4, (1,), generator=g).item()) for _ in counts]
        rec = make_recording(f"rand-{ci}", 900 + ci, targets, counts, pads, D=h.weight.shape[1])
        check_vs_reference(f"random-{ci} tgt={targets} T={T}", h, rec)

    # 3) 长录音上限：T=4096、L=32，多窗口流式 vs 整段参考 -------------------
    big_head = make_head(D=6, V=12, seed=424242)
    big_targets = [1 + (i % 10) for i in range(MAX_LABELS_PER_REC)]  # 含多处重字
    big_counts = split_counts(MAX_VALID_FRAMES_PER_REC, 8, seed=4242)
    big_pads = [1] * 8
    big_rec = make_recording("utt-big-4096", 424242, big_targets, big_counts, big_pads, D=6)
    check_vs_reference("max-size T=4096 L=32", big_head, big_rec)
    _, big_spec = normalize_batch_request(copy.deepcopy(payload(big_head, [big_rec])))
    big_out = align_recording(big_spec[0], big_head)
    big_ref_score, big_ref_path, _ = reference_full_viterbi_path(big_spec[0], big_head)
    check("max-size full state path identical to full Viterbi",
          big_out.path_states == big_ref_path
          and abs(big_out.score - big_ref_score) == 0.0)
    check("max-size windows all <=64",
          max(big_out.window_valid_frames) <= MAX_FORWARD_FRAMES,
          str(big_out.window_valid_frames))
    check("max-size window count == ceil(4096/64)=64",
          len(big_out.window_valid_frames) == 64, str(len(big_out.window_valid_frames)))
    check("max-size head calls == 128 (64 forward + 64 recompute)",
          big_out.head_forward_calls == 128, str(big_out.head_forward_calls))
    check("max-size recomputed frames == 4096",
          big_out.recomputed_alignment_frames == 4096,
          str(big_out.recomputed_alignment_frames))
    check("max-size alignment peak <=128KiB",
          big_out.alignment_peak_bytes <= ALIGNMENT_BUDGET_BYTES,
          f"{big_out.alignment_peak_bytes} B")

    # 4) 重字分段：[3,3] 与三重重复必须各自成段、互不重叠 -------------------
    rep_rec = make_recording("rep", 555, [3, 3], [8], [2], D=5)
    rep_resp = run_batch_alignment(payload(head, [rep_rec]))
    ivs = result_by_id(rep_resp, "rep")["target_intervals"]
    check("repeat [3,3] two separate intervals",
          len(ivs) == 2 and ivs[0]["label"] == 3 and ivs[1]["label"] == 3
          and ivs[0]["end_frame"] <= ivs[1]["start_frame"]
          and ivs[0]["start_frame"] != ivs[1]["start_frame"], str(ivs))
    tri_rec = make_recording("tri", 556, [4, 4, 4], [10], [0], D=5)
    tri_ivs = result_by_id(run_batch_alignment(payload(head, [tri_rec])), "tri")["target_intervals"]
    check("triple repeat three ordered segments",
          len(tri_ivs) == 3
          and tri_ivs[0]["end_frame"] <= tri_ivs[1]["start_frame"]
          and tri_ivs[1]["end_frame"] <= tri_ivs[2]["start_frame"], str(tri_ivs))

    # 5) 切块 / 补齐内容 / 录音顺序不变性 -----------------------------------
    base_rec = make_recording("inv", 777, [2, 2, 5, 2], [30, 27, 23], [1, 2, 0], D=5)
    base_resp = run_batch_alignment(payload(head, [base_rec]))
    base_r = result_by_id(base_resp, "inv")
    # 5a) 同样的有效帧换一种切块
    _, spec = normalize_batch_request(copy.deepcopy(payload(head, [base_rec])))
    valid = spec[0].features
    alt_counts = split_counts(int(valid.shape[0]), 5, seed=31337)
    alt_rec = make_recording("inv", 777, [2, 2, 5, 2], alt_counts, [0] * 5, D=5)
    # 用同样的有效帧内容覆盖随机特征，只改变切块方式
    cursor = 0
    for ch, n in zip(alt_rec["chunks"], alt_counts):
        ch["features"] = (valid[cursor:cursor + n].tolist()
                          + [[0.0] * 5 for _ in ch["features"][n:]])
        cursor += n
    alt_r = result_by_id(run_batch_alignment(payload(head, [alt_rec])), "inv")
    check("re-chunk score identical", base_r["log_probability"] == alt_r["log_probability"],
          f"{base_r['log_probability']} vs {alt_r['log_probability']}")
    check("re-chunk intervals identical",
          base_r["target_intervals"] == alt_r["target_intervals"])
    # 5b) 补齐内容改变（非零填充）结果不变
    pad_rec = make_recording("inv", 777, [2, 2, 5, 2], [30, 27, 23], [1, 2, 0],
                             D=5, pad_value=999.0)
    # 保留有效帧与 base 完全一致（同 seed 生成），仅补齐值不同
    pad_r = result_by_id(run_batch_alignment(payload(head, [pad_rec])), "inv")
    check("padding-content score identical",
          pad_r["log_probability"] == base_r["log_probability"])
    check("padding-content intervals identical",
          pad_r["target_intervals"] == base_r["target_intervals"])
    check("padding frames skipped",
          pad_r["diagnostics"]["padded_frames_skipped"] == 3)
    # 5c) 录音顺序打乱：按录音号结果照旧
    other = make_recording("other", 778, [1, 2, 1], [20], [1], D=5)
    third = make_recording("third", 779, [5, 5], [16, 10], [0, 2], D=5)
    r_order1 = run_batch_alignment(payload(head, [base_rec, other, third]))
    r_order2 = run_batch_alignment(payload(head, [third, base_rec, other]))
    for rid in ("inv", "other", "third"):
        a = result_by_id(r_order1, rid)
        b = result_by_id(r_order2, rid)
        check(f"order-invariance score {rid}",
              a["log_probability"] == b["log_probability"])
        check(f"order-invariance intervals {rid}",
              a["target_intervals"] == b["target_intervals"])

    # 6) 双录音合批：恰两条可对齐且合计 ≤64 → 只前向一次 -------------------
    ra = make_recording("batch-a", 801, [1, 2, 1], [28], [2], D=5)
    rb = make_recording("batch-b", 802, [3, 3], [30], [0], D=5)
    bresp = run_batch_alignment(payload(head, [ra, rb]))
    check("batch(2 recs, 58 frames) single forward",
          bresp["batch_summary"]["head_forward_calls"] == 1
          and bresp["batch_summary"]["single_forward_batched"] is True,
          str(bresp["batch_summary"]))
    check("batch per-rec calls zero & flagged",
          all(result_by_id(bresp, r)["diagnostics"]["head_forward_calls"] == 0
              and result_by_id(bresp, r)["diagnostics"]["batched_single_forward"] is True
              for r in ("batch-a", "batch-b")))
    check("batch recomputed frames zero",
          bresp["batch_summary"]["recomputed_alignment_frames"] == 0)
    # 与非合批路径结果一致
    for rj, rid in ((ra, "batch-a"), (rb, "batch-b")):
        solo = result_by_id(run_batch_alignment(payload(head, [rj])), rid)
        batched = result_by_id(bresp, rid)
        check(f"batched==solo score {rid}",
              solo["log_probability"] == batched["log_probability"])
        check(f"batched==solo intervals {rid}",
              solo["target_intervals"] == batched["target_intervals"])
    # 边界：合计恰好 64 仍合批；65 不合批
    r64a = make_recording("e64-a", 803, [1], [32], [0], D=5)
    r64b = make_recording("e64-b", 804, [2], [32], [0], D=5)
    resp64 = run_batch_alignment(payload(head, [r64a, r64b]))
    check("total==64 still single forward",
          resp64["batch_summary"]["head_forward_calls"] == 1,
          str(resp64["batch_summary"]["head_forward_calls"]))
    r65a = make_recording("e65-a", 805, [1], [33], [0], D=5)
    resp65 = run_batch_alignment(payload(head, [r65a, r64b]))
    check("total==65 no batching, 2 calls",
          resp65["batch_summary"]["head_forward_calls"] == 2
          and resp65["batch_summary"]["single_forward_batched"] is False,
          str(resp65["batch_summary"]["head_forward_calls"]))
    # 4 条小录音不合批；3 条录音（2 合法 + 1 非法）仍对两合法条合批一次
    four = [make_recording(f"four-{i}", 810 + i, [1 + (i % 3)], [6], [0], D=5)
            for i in range(4)]
    resp4 = run_batch_alignment(payload(head, four))
    check("4 recordings no batching, 4 calls",
          resp4["batch_summary"]["head_forward_calls"] == 4
          and resp4["batch_summary"]["single_forward_batched"] is False)
    illegal_short = make_recording("ill-short", 820, [6, 6], [1], [1], D=5)  # 需 3 帧
    mix = run_batch_alignment(payload(head, [ra, rb, illegal_short]))
    check("2 legal + 1 illegal: single batched forward",
          mix["batch_summary"]["head_forward_calls"] == 1
          and mix["batch_summary"]["single_forward_batched"] is True
          and mix["batch_summary"]["recordings_illegal"] == 1,
          str(mix["batch_summary"]))
    ill = result_by_id(mix, "ill-short")
    check("illegal rec reason only, empty intervals",
          ill["legal_alignment"] is False and ill["log_probability"] is None
          and ill["target_intervals"] == [] and "空白" in (ill["reason"] or "")
          and "至少需要 3" in (ill["reason"] or ""), ill.get("reason", ""))
    check("legal recs still computed in mixed batch",
          all(result_by_id(mix, r)["legal_alignment"] for r in ("batch-a", "batch-b")))

    # 7) 多窗长录音的前向次数与重算帧数（不合批路径） ----------------------
    long_a = make_recording("long-a", 901, [1, 2, 3, 2, 1], [100, 100], [1, 1], D=5)
    long_b = make_recording("long-b", 902, [4, 4], [70], [0], D=5)
    lr = run_batch_alignment(payload(head, [long_a, long_b]))
    da = result_by_id(lr, "long-a")["diagnostics"]
    db = result_by_id(lr, "long-b")["diagnostics"]
    # long-a: T=200 → 4 窗 (64,64,64,8)，calls=8（4 前向+4 重算），重算 200；
    # long-b: T=70 → 2 窗 (64,6)，calls=4，重算 70
    check("long-a windows [64,64,64,8]", da["window_valid_frames"] == [64, 64, 64, 8],
          str(da["window_valid_frames"]))
    check("long-a calls=8 recomputed=200",
          da["head_forward_calls"] == 8 and da["recomputed_alignment_frames"] == 200,
          str((da["head_forward_calls"], da["recomputed_alignment_frames"])))
    check("long-b windows [64,6] calls=4 recomputed=70",
          db["window_valid_frames"] == [64, 6]
          and db["head_forward_calls"] == 4 and db["recomputed_alignment_frames"] == 70,
          str((db["window_valid_frames"], db["head_forward_calls"], db["recomputed_alignment_frames"])))
    check("batch long no batching", lr["batch_summary"]["single_forward_batched"] is False)
    check("batch long total calls=12",
          lr["batch_summary"]["head_forward_calls"] == 12)
    check("batch long recomputed=270",
          lr["batch_summary"]["recomputed_alignment_frames"] == 270)
    check("batch long alignment peak <=128KiB",
          lr["batch_summary"]["alignment_peak_bytes"] <= ALIGNMENT_BUDGET_BYTES,
          f"{lr['batch_summary']['alignment_peak_bytes']} B")

    # 8) 请求结构错误 → RequestShapeError（HTTP 层映射 400） ----------------
    def expect_400(name: str, bad: dict) -> None:
        try:
            run_batch_alignment(bad)
            check(name, False, "未拒绝非法请求")
        except RequestShapeError as exc:
            check(name, True, str(exc)[:80])

    expect_400("5 recordings rejected",
               payload(head, [make_recording(f"r{i}", 9000 + i, [1], [2], D=5)
                              for i in range(MAX_RECORDINGS + 1)]))
    # 上限只约束有效帧：4097 个有效帧（另带补齐）被拒绝
    over = make_recording("over", 9001, [1],
                          [MAX_VALID_FRAMES_PER_REC + 1], [3], D=5)
    expect_400("4097 valid frames rejected", payload(head, [over]))
    # 大量补齐但有效帧不超限：接受且结果只取决于有效帧
    padded_ok = make_recording("pad-ok", 9011, [1, 2],
                               [MAX_VALID_FRAMES_PER_REC], [128], D=5)
    resp_pad = run_batch_alignment(payload(head, [padded_ok]))
    r_pad = result_by_id(resp_pad, "pad-ok")
    check("4096 valid + 128 padding accepted",
          r_pad["legal_alignment"] is True
          and r_pad["diagnostics"]["total_valid_frames"] == MAX_VALID_FRAMES_PER_REC
          and r_pad["diagnostics"]["padded_frames_skipped"] == 128,
          str(r_pad["diagnostics"]))
    expect_400("33 labels rejected",
               payload(head, [make_recording("l33", 9002, list(range(1, MAX_LABELS_PER_REC + 2)),
                                             [40], D=5)]))
    dup = [make_recording("dup", 9003, [1], [2], D=5),
           make_recording("dup", 9004, [2], [2], D=5)]
    expect_400("duplicate recording_id rejected", payload(head, dup))
    expect_400("blank label in targets rejected",
               payload(head, [make_recording("z", 9005, [0, 1], [2], D=5)]))
    expect_400("float32 precision rejected", {**payload(head, [ra]), "precision": "float32"})
    expect_400("empty recordings rejected", {**payload(head, []), "recordings": []})
    expect_400("label beyond vocab rejected",
               payload(head, [make_recording("v", 9006, [99], [2], D=5)]))

    # 9) 确定性：同请求两次结果逐字节相同（固定同分规则） -------------------
    r1 = run_batch_alignment(payload(head, [ra, rb, long_a]))
    r2 = run_batch_alignment(payload(head, [ra, rb, long_a]))
    check("deterministic repeated runs", json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True))

    # 10) 示例文件端到端 ----------------------------------------------------
    for fname in ("batch_align_basic.json", "batch_align_long.json", "batch_align_illegal.json"):
        p = os.path.join(EX_DIR, fname)
        req = json.load(open(p, encoding="utf-8"))
        resp = run_batch_alignment(req)
        check(f"example {fname} ok", resp["status"] == "ok")
        if fname == "batch_align_basic.json":
            check("basic example single forward",
                  resp["batch_summary"]["head_forward_calls"] == 1)
            if write_expected:
                out = os.path.join(EX_DIR, "batch_align_expected_response.json")
                with open(out, "w", encoding="utf-8") as f:
                    json.dump(resp, f, ensure_ascii=False, indent=2)
                print("wrote", out)
        if fname == "batch_align_long.json":
            check("long example multi-window",
                  resp["batch_summary"]["head_forward_calls"] > 1
                  and resp["batch_summary"]["recomputed_alignment_frames"] > 0)
        if fname == "batch_align_illegal.json":
            check("illegal example one reason only",
                  resp["batch_summary"]["recordings_illegal"] == 1
                  and resp["batch_summary"]["recordings_legal"] == 2)

    # 11) FastAPI TestClient -----------------------------------------------
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    h = client.get("/health")
    check("GET /health 200", h.status_code == 200 and h.json()["status"] == "ok", h.text[:160])
    p = client.post("/align/batch", json=payload(head, [ra, rb]))
    check("POST /align/batch 200 single forward",
          p.status_code == 200 and p.json()["batch_summary"]["head_forward_calls"] == 1,
          p.text[:200])
    p_alias = client.post("/api/ctc/align/batch", json=payload(head, [ra, rb, illegal_short]))
    check("alias path 200 with illegal rec",
          p_alias.status_code == 200
          and p_alias.json()["batch_summary"]["recordings_illegal"] == 1, p_alias.text[:200])
    bad_resp = client.post("/align/batch", json=payload(head, dup))
    check("duplicate id -> 400", bad_resp.status_code == 400, bad_resp.text[:160])
    bad_resp2 = client.post("/align/batch", json={"recordings": []})
    check("empty recordings -> 400", bad_resp2.status_code == 400, bad_resp2.text[:160])

    print("\n" + "=" * 78)
    if FAILURES:
        print(f"BATCH SELF-CHECK FAILED: {len(FAILURES)} / {CHECKS} checks failed")
        for f in FAILURES:
            print("  -", f)
        return 1
    print(f"BATCH SELF-CHECK ALL PASSED: {CHECKS} checks")
    print(f"合批样例前向次数: {bresp['batch_summary']['head_forward_calls']}；"
          f"长录音批量前向次数: {lr['batch_summary']['head_forward_calls']}，"
          f"重算帧数: {lr['batch_summary']['recomputed_alignment_frames']}")
    print(f"声学输出峰值(max): {lr['batch_summary']['acoustic_output_peak_bytes']} B；"
          f"对齐状态峰值(max): {lr['batch_summary']['alignment_peak_bytes']} B "
          f"(预算 {ALIGNMENT_BUDGET_BYTES} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

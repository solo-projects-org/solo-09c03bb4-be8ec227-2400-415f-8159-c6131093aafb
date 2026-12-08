"""批量 CTC 强制对齐引擎（FastAPI 与 CPU PyTorch，全程 float64）。

任务语义
========
标注员需要按转写在录音中定位逐字片段。本模块在一个请求内接收 **1..4 条录音**，
共用同一组线性声学头，返回每条录音的**最大概率合法 CTC 路径**（Viterbi）的
对数概率与每个目标标签对应的有效帧区间（左闭右开），相邻相同标签（重字）分别
成段。

硬性约束（全部由代码路径与显式记账保证，响应中回传实测值）
----------------------------------------------------------
1. 每条录音有效帧 ≤ 4096、目标标签 ≤ 32 个；补齐帧（块尾 ``valid_frames`` 之外
   的行）不参与任何计算。
2. 声学头每次前向最多覆盖 64 个**有效帧**（``MAX_FORWARD_FRAMES=64``）：长录音
   的有效帧按时间切成 ≤64 帧的窗口，逐窗口前向；任何一次 head 调用的输入行数
   都不超过 64，函数内对该不变量有断言。
3. 当且仅当请求里恰有两条**可对齐**录音且二者有效帧合计 ≤ 64 时，把两条录音的
   有效帧在时间维拼成一个 batch 只做一次 head 前向（``head_forward_calls=1``）；
   其余情形按录音、按窗口顺序前向。
4. 受限推理：任何时刻驻留的声学输出最多覆盖 64 个有效帧；不保存整段声学输出。
5. 对齐分数表、回溯记录与临时数组的总峰值 ≤ 128 KiB
   （``ALIGNMENT_BUDGET_BYTES=128*1024``，运行时断言）。采用「窗口边界检查点 +
   回溯期逐窗口重算」的流式 Viterbi：前向只留每个窗口末端的边界向量，回溯时
   从边界检查点重跑该窗口的 Viterbi。重算的是 DP 行；单窗口录音（含双录音
   合批）的声学输出在整个处理期间驻留，故其重算对齐帧数为 0。
6. 全部数值以 float64 计算；Viterbi 同分采用固定规则（见
   :func:`viterbi_row`），因此改变切块方式、补齐内容或录音顺序，按录音号得到的
   分数与区间完全不变。

响应中报告两项实测峰值（声学输出峰值字节、对齐状态峰值字节）、声学头前向次数
与重算对齐帧数，口径在 ``memory_breakdown`` 中完全公开。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .ctc_chunk import (
    BLANK_LABEL,
    AlignmentMemoryMeter,
    RequestShapeError,
    _jump_masks,
    expanded_labels,
    minimum_required_frames,
)

logger = logging.getLogger("batch_align")

MAX_RECORDINGS = 4
MAX_VALID_FRAMES_PER_REC = 4096
MAX_LABELS_PER_REC = 32
MAX_FORWARD_FRAMES = 64
ALIGNMENT_BUDGET_BYTES = 128 * 1024
DEFAULT_SEED = 20261208
DEFAULT_HEAD_SCALE = 0.35
DEFAULT_BIAS_SCALE = 0.15
_DT = torch.float64
_DT_BYTES = 8

_NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# 显式记账：度量声学输出驻留字节的高水位
# ---------------------------------------------------------------------------
class PeakMeter:
    """记录当前驻留字节与历史高水位。"""

    def __init__(self) -> None:
        self.current_bytes = 0
        self.peak_bytes = 0

    def add(self, nbytes: int) -> None:
        self.current_bytes += int(nbytes)
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes

    def remove(self, nbytes: int) -> None:
        self.current_bytes = max(0, self.current_bytes - int(nbytes))


# ---------------------------------------------------------------------------
# 请求归一化
# ---------------------------------------------------------------------------
@dataclass
class HeadSpec:
    weight: torch.Tensor   # (V, D)，nn.Linear 约定
    bias: torch.Tensor     # (V,)
    provided: bool
    seed: int


@dataclass
class RecSpec:
    rec_id: str
    features: torch.Tensor          # 去补齐后拼接的有效帧 (T, D)，float64
    chunk_rows: list[int]           # 原始各块行数
    chunk_valid: list[int]          # 原始各块有效帧数
    padded_skipped: int
    targets: list[int]


def _pick(d: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_head(raw: dict[str, Any], dim: int, max_label: int) -> HeadSpec:
    head = _pick(raw, ["head", "acoustic_head", "linear_head", "head_params", "model"])
    weight = bias = None
    if isinstance(head, dict):
        weight = _pick(head, ["weight", "W", "weight_matrix", "weights", "linear_weight"])
        bias = _pick(head, ["bias", "b", "bias_vector", "linear_bias", "biases"])
    if weight is None:
        weight = _pick(raw, ["weight", "W", "head_weight", "linear_weight"])
    if bias is None:
        bias = _pick(raw, ["head_bias", "linear_bias", "bias_vector"])

    seed = int(_pick(raw, ["seed"], DEFAULT_SEED))
    if weight is not None:
        W = torch.tensor(weight, dtype=_DT)
        if W.ndim != 2:
            raise RequestShapeError("head.weight 必须是二维数组，nn.Linear 约定形状 (V, D)")
        if W.shape[1] == dim:
            V = W.shape[0]
        elif W.shape[0] == dim:
            W = W.transpose(0, 1).contiguous()  # 兼容 (D, V) 写法
            V = W.shape[0]
        else:
            raise RequestShapeError(
                f"head.weight 形状 {tuple(W.shape)} 与特征维度 D={dim} 不匹配"
                "（应为 (V, D) 或 (D, V)）")
        if bias is not None:
            b = torch.tensor(bias, dtype=_DT)
            if b.shape != (V,):
                raise RequestShapeError(f"head.bias 形状应为 ({V},)，实际 {tuple(b.shape)}")
        else:
            b = torch.zeros(V, dtype=_DT)
        return HeadSpec(weight=W, bias=b, provided=True, seed=seed)

    vocab_hint = _pick(raw, ["vocab_size", "V", "num_classes", "n_classes", "vocab"])
    V = int(vocab_hint) if vocab_hint is not None else max_label + 1
    if V <= BLANK_LABEL:
        raise RequestShapeError("vocab_size 必须大于 blank=0，或在请求中显式提供 head")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    W = torch.randn(V, dim, generator=gen, dtype=_DT) * DEFAULT_HEAD_SCALE
    b = torch.randn(V, generator=gen, dtype=_DT) * DEFAULT_BIAS_SCALE
    logger.info("未提供 head，使用 seed=%s 确定性生成 (V=%d,D=%d) 声学头", seed, V, dim)
    return HeadSpec(weight=W, bias=b, provided=False, seed=seed)


def _parse_recording(idx: int, item: Any, blank: int) -> RecSpec:
    if not isinstance(item, dict):
        raise RequestShapeError(f"recordings[{idx}] 必须是 JSON 对象")
    rec_id = _pick(item, ["recording_id", "rec_id", "id", "name", "utt_id", "utterance_id"])
    if rec_id is None:
        raise RequestShapeError(f"recordings[{idx}] 缺少录音号字段 recording_id")
    if not isinstance(rec_id, str) or not rec_id:
        raise RequestShapeError(f"recordings[{idx}].recording_id 必须是非空字符串")

    raw_chunks = _pick(item, ["chunks", "feature_chunks", "blocks", "segments",
                              "chunk_features", "features"])
    if raw_chunks is None:
        raise RequestShapeError(f"录音 {rec_id} 缺少特征块 chunks")
    if not isinstance(raw_chunks, list) or len(raw_chunks) == 0:
        raise RequestShapeError(f"录音 {rec_id} 的 chunks 必须是非空数组")

    dim: Optional[int] = None
    valid_parts: list[torch.Tensor] = []
    chunk_rows: list[int] = []
    chunk_valid: list[int] = []
    padded_skipped = 0
    for ci, ch in enumerate(raw_chunks):
        vf: Any = None
        if isinstance(ch, dict):
            feats = _pick(ch, ["features", "feature", "frames", "x", "data", "values"])
            vf = _pick(ch, ["valid_frames", "valid_length", "valid_len", "length",
                            "n_valid", "valid_frame_count", "num_valid_frames"])
        elif isinstance(ch, list):
            feats = ch
        else:
            raise RequestShapeError(f"录音 {rec_id} chunks[{ci}] 必须是对象或二维特征数组")
        if feats is None or not isinstance(feats, list) or not feats:
            raise RequestShapeError(f"录音 {rec_id} chunks[{ci}] 缺少非空 features 二维数组")
        t = torch.tensor(feats, dtype=_DT)
        if t.ndim != 2:
            raise RequestShapeError(f"录音 {rec_id} chunks[{ci}].features 必须是二维数组 [帧数,D]")
        rows, d = t.shape
        if dim is None:
            dim = d
        elif d != dim:
            raise RequestShapeError(
                f"录音 {rec_id} chunks[{ci}] 特征维度 {d} 与首块 {dim} 不一致")
        n_valid = rows if vf is None else int(vf)
        if n_valid < 0 or n_valid > rows:
            raise RequestShapeError(
                f"录音 {rec_id} chunks[{ci}].valid_frames={n_valid} 超出帧数 {rows}（或为负）")
        if n_valid > 0:
            valid_parts.append(t[:n_valid].contiguous())
        chunk_rows.append(rows)
        chunk_valid.append(n_valid)
        padded_skipped += rows - n_valid

    if dim is None:
        raise RequestShapeError(f"录音 {rec_id} 特征块为空")
    features = torch.cat(valid_parts, dim=0) if valid_parts else torch.empty((0, dim), dtype=_DT)

    targets = _pick(item, ["targets", "target", "labels", "target_labels", "transcription"])
    if targets is None or not isinstance(targets, list) or len(targets) == 0:
        raise RequestShapeError(f"录音 {rec_id} 缺少非空目标标签 targets")
    if len(targets) > MAX_LABELS_PER_REC:
        raise RequestShapeError(
            f"录音 {rec_id} 目标标签 {len(targets)} 个，超过上限 {MAX_LABELS_PER_REC}")
    norm_targets: list[int] = []
    for ti, tg in enumerate(targets):
        if not _is_int(tg):
            raise RequestShapeError(f"录音 {rec_id} targets[{ti}]={tg!r} 不是整数标签")
        if tg == blank:
            raise RequestShapeError(f"录音 {rec_id} targets 含空白标签 0；目标只允许非空标签 (>=1)")
        if tg < 0:
            raise RequestShapeError(f"录音 {rec_id} targets[{ti}]={tg} 为负标签")
        norm_targets.append(int(tg))

    T = sum(chunk_valid)
    if T > MAX_VALID_FRAMES_PER_REC:
        raise RequestShapeError(
            f"录音 {rec_id} 有效帧 {T} 超过单条上限 {MAX_VALID_FRAMES_PER_REC}（补齐帧不计入）")
    return RecSpec(rec_id=rec_id, features=features, chunk_rows=chunk_rows,
                   chunk_valid=chunk_valid, padded_skipped=padded_skipped,
                   targets=norm_targets)


def normalize_batch_request(raw: Any) -> tuple[HeadSpec, list[RecSpec]]:
    if not isinstance(raw, dict):
        raise RequestShapeError("请求体必须是 JSON 对象")
    precision = str(_pick(raw, ["precision", "dtype", "compute_dtype"], "float64")).lower()
    if precision not in ("float64", "double", "fp64"):
        raise RequestShapeError("批量强制对齐接口按要求仅支持 float64 计算")
    blank = int(_pick(raw, ["blank", "blank_label", "blank_id"], BLANK_LABEL))
    if blank != BLANK_LABEL:
        raise RequestShapeError("本接口约定 blank=0（0 专作空白标签）")

    raw_recs = _pick(raw, ["recordings", "records", "items", "utterances", "audios"])
    if not isinstance(raw_recs, list) or len(raw_recs) == 0:
        raise RequestShapeError("recordings 必须是包含 1..4 条录音的非空数组")
    if len(raw_recs) > MAX_RECORDINGS:
        raise RequestShapeError(f"单请求最多 {MAX_RECORDINGS} 条录音，收到 {len(raw_recs)}")

    recs = [_parse_recording(i, item, blank) for i, item in enumerate(raw_recs)]
    ids = [r.rec_id for r in recs]
    if len(set(ids)) != len(ids):
        raise RequestShapeError(f"录音号必须唯一，收到重复：{ids}")
    dims = {int(r.features.shape[1]) for r in recs}
    if len(dims) != 1:
        raise RequestShapeError(f"各录音特征维度必须一致（共用同一声学头），实际 {sorted(dims)}")
    max_label = max((t for r in recs for t in r.targets), default=0)
    head = _parse_head(raw, dims.pop(), max_label)
    V = head.weight.shape[0]
    for r in recs:
        bad = [t for t in r.targets if t >= V]
        if bad:
            raise RequestShapeError(
                f"录音 {r.rec_id} 目标标签 {bad[0]} 超出词表范围 [1, {V - 1}]")
    return head, recs


# ---------------------------------------------------------------------------
# CTC Viterbi 原语（log 空间，向量化行递推，固定同分规则）
# ---------------------------------------------------------------------------
def viterbi_row(prev: torch.Tensor, emission: torch.Tensor,
                jump_dest_mask: torch.Tensor) -> torch.Tensor:
    """Viterbi 一行递推，返回当前帧各状态的最大对数分。

    候选三选一，**固定同分规则**：``torch.max`` 在等分时返回最小下标，候选按
    ``[stay(0), advance1(1), jump2(2)]`` 顺序堆叠，因此同分优先顺序为
    停留 > 前进一格 > 前进两格。整段 Viterbi 与流式（窗口切分）Viterbi 共用本
    函数，保证切块/补齐/录音顺序不变性。
    """
    U = prev.numel()
    stay = prev
    adv1 = torch.cat([prev.new_full((1,), _NEG_INF), prev[:-1]])
    jump2 = torch.cat([prev.new_full((2,), _NEG_INF), prev[:-2]])
    jump = torch.where(jump_dest_mask.bool(), jump2, prev.new_full((U,), _NEG_INF))
    candidates = torch.stack([stay, adv1, jump], dim=0)   # (3, U)
    best, _ = torch.max(candidates, dim=0)                # 等分时取最小候选下标
    return emission + best


def viterbi_row_with_choice(prev: torch.Tensor, emission: torch.Tensor,
                            jump_dest_mask: torch.Tensor
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    """同 :func:`viterbi_row`，额外返回每状态的回溯选择（0 停留/1 前进一格/2 前进两格）。"""
    U = prev.numel()
    stay = prev
    adv1 = torch.cat([prev.new_full((1,), _NEG_INF), prev[:-1]])
    jump2 = torch.cat([prev.new_full((2,), _NEG_INF), prev[:-2]])
    jump = torch.where(jump_dest_mask.bool(), jump2, prev.new_full((U,), _NEG_INF))
    candidates = torch.stack([stay, adv1, jump], dim=0)
    best, choice = torch.max(candidates, dim=0)
    return emission + best, choice.to(torch.int8)


def _virtual_prev(U: int) -> torch.Tensor:
    v = torch.full((U,), _NEG_INF, dtype=_DT)
    v[0] = 0.0
    return v


def gather_emissions(logp: torch.Tensor, z: list[int]) -> torch.Tensor:
    return torch.stack([logp[:, u_label] for u_label in z], dim=1)


def _head_forward(feat: torch.Tensor, head: HeadSpec, meter: PeakMeter,
                  note: str) -> torch.Tensor:
    """声学头唯一入口：断言每次前向 ≤64 个有效帧，记账后返回 log_softmax 输出。"""
    n = int(feat.shape[0])
    assert 0 < n <= MAX_FORWARD_FRAMES, (
        f"声学头单次前向覆盖 {n} 个有效帧，超过上限 {MAX_FORWARD_FRAMES}（{note}）")
    with torch.no_grad():
        logits = feat @ head.weight.t() + head.bias
        logp = F.log_softmax(logits, dim=-1)
    # 驻留口径：logits 与 logp 两张同形表（logits 在 log_softmax 后即无引用，
    # 但记账按高水位保守计入同时存活的瞬间）。
    nbytes = (logits.numel() + logp.numel()) * _DT_BYTES
    meter.add(nbytes)
    return logp


def _release(logp: torch.Tensor, meter: PeakMeter) -> None:
    meter.remove(logp.numel() * _DT_BYTES * 2)


# ---------------------------------------------------------------------------
# 单条录音的流式 Viterbi 对齐
# ---------------------------------------------------------------------------
@dataclass
class AlignOutcome:
    legal: bool
    reason: Optional[str]
    score: Optional[float]
    intervals: Optional[list[dict[str, int]]]
    head_forward_calls: int
    recomputed_alignment_frames: int
    acoustic_peak_bytes: int
    alignment_peak_bytes: int
    total_valid_frames: int
    window_valid_frames: list[int]
    batched_single_forward: bool
    memory_breakdown: dict[str, Any]
    path_states: Optional[list[int]] = None   # 展开状态序列（自测用，不进 HTTP 响应）


def _illegal_reason(rec: RecSpec) -> str:
    min_t = minimum_required_frames(rec.targets)
    equal_pairs = sum(1 for a, b in zip(rec.targets, rec.targets[1:]) if a == b)
    T = int(rec.features.shape[0])
    if T < min_t:
        return (
            f"录音 {rec.rec_id} 无合法 CTC 对齐：目标长度 L={len(rec.targets)}，"
            f"其中相邻相同标签 {equal_pairs} 对，每对须由至少 1 个空白(0)帧隔开，"
            f"故至少需要 {min_t} 个有效帧，而有效帧合计 T={T}（各块有效帧 {rec.chunk_valid}）。")
    return (
        f"录音 {rec.rec_id} 无合法 CTC 对齐：Viterbi 在展开目标长度 "
        f"U={2 * len(rec.targets) + 1} 下不可达，有效帧 T={T}，目标 {rec.targets}。")


def _traceback_to_intervals(path_states: list[int], targets: list[int]
                            ) -> list[dict[str, int]]:
    """把展开状态路径转换为每个目标位的有效帧区间 [start, end)（左闭右开）。

    CTC 合法路径上展开状态下标单调不减，每个目标位对应一个连续帧段；重字
    （相邻相同标签）是两个不同的展开状态，天然分成两段。
    """
    L = len(targets)
    target_state_to_pos = {2 * i + 1: i for i in range(L)}  # 展开序列奇数位为目标
    starts = [-1] * L
    ends = [-1] * L
    for t in range(len(path_states) - 1, -1, -1):
        i = target_state_to_pos.get(path_states[t])
        if i is None:
            continue
        if ends[i] < 0:
            ends[i] = t + 1   # 逆序首次遇到 = 段末端（开区间）
        starts[i] = t         # 逆序最后遇到 = 段首
    intervals = []
    for i, label in enumerate(targets):
        intervals.append({
            "target_position": i,
            "label": int(label),
            "start_frame": int(starts[i]),
            "end_frame": int(ends[i]),
        })
    return intervals


def align_recording(rec: RecSpec, head: HeadSpec, *,
                    batched_logp: Optional[torch.Tensor] = None,
                    batched_single_forward: bool = False) -> AlignOutcome:
    """对单条录音执行受限流式 Viterbi 强制对齐。

    ``batched_logp``
        双录音合批且仅一次前向时，由调用方传入该录音对应的 logp 切片（已覆盖
        全部有效帧，窗口数为 1），本函数不再调用声学头，也不负责释放它。
    """
    blank = BLANK_LABEL
    T = int(rec.features.shape[0])
    z = expanded_labels(rec.targets, blank)
    U = len(z)
    jdm, _ = _jump_masks(z, blank, _DT)
    acoustic_meter = PeakMeter()
    align_meter = AlignmentMemoryMeter()
    window_frames: list[int] = []
    head_calls = 0
    recomputed_frames = 0

    # ---- 合法性预检（最少帧数；不满足则不做任何前向） --------------------
    min_t = minimum_required_frames(rec.targets)
    if T < min_t:
        return AlignOutcome(
            legal=False, reason=_illegal_reason(rec), score=None, intervals=None,
            head_forward_calls=0, recomputed_alignment_frames=0,
            acoustic_peak_bytes=0, alignment_peak_bytes=align_meter.peak_bytes,
            total_valid_frames=T, window_valid_frames=[],
            batched_single_forward=False,
            memory_breakdown={"dtype_bytes": _DT_BYTES, "expanded_length_U": U,
                              "note": "最少帧数预检失败，未执行声学头前向"})

    # ---- 窗口切分（仅按有效帧，每窗 ≤64） --------------------------------
    starts = list(range(0, T, MAX_FORWARD_FRAMES))
    n_win = len(starts)
    for s in starts:
        window_frames.append(min(MAX_FORWARD_FRAMES, T - s))

    # 边界检查点：保留前 n_win-1 个窗口末端的 Viterbi 向量（全程驻留）
    checkpoints: list[torch.Tensor] = []
    boundary_bytes = max(0, n_win - 1) * U * _DT_BYTES
    align_meter.add(boundary_bytes)

    # ------------------------------------------------------------------
    # 阶段 A：前向扫描。每窗至多 64 有效帧；只保留窗口末端边界向量。
    # 单窗口录音保留该窗 logp 供回溯免重算（驻留仍只覆盖 ≤64 有效帧）。
    # ------------------------------------------------------------------
    prev = _virtual_prev(U)
    kept_logp: Optional[torch.Tensor] = None
    for w, s in enumerate(starts):
        n = window_frames[w]
        if batched_logp is not None:
            logp = batched_logp[s:s + n]
        else:
            logp = _head_forward(rec.features[s:s + n], head, acoustic_meter,
                                 f"rec {rec.rec_id} forward window {w}")
            head_calls += 1
        E = gather_emissions(logp, z)
        work_bytes = 6 * U * _DT_BYTES   # 行递推临时张量（shift/where/stack 等）
        align_meter.add(E.numel() * _DT_BYTES + work_bytes)
        try:
            for t in range(n):
                prev = viterbi_row(prev, E[t], jdm)
        finally:
            align_meter.remove(E.numel() * _DT_BYTES + work_bytes)
        if w < n_win - 1:
            checkpoints.append(prev.detach().clone())
        elif batched_logp is None and n_win == 1:
            kept_logp = logp            # 唯一窗口：保留到回溯阶段
        if batched_logp is None and kept_logp is not logp:
            _release(logp, acoustic_meter)
        del E

    # 终止：两个合法终止状态 U-1（末尾空白）与 U-2（最后目标）；
    # torch.max 同分时取偏移 0，即优先 U-2（最后目标直接收尾）。
    final_score, final_off = torch.max(torch.stack([prev[U - 2], prev[U - 1]]), dim=0)
    final_u = int(final_off.item()) + (U - 2)
    if not torch.isfinite(final_score):
        if kept_logp is not None:
            _release(kept_logp, acoustic_meter)
        align_meter.remove(boundary_bytes)
        return AlignOutcome(
            legal=False, reason=_illegal_reason(rec), score=None, intervals=None,
            head_forward_calls=head_calls, recomputed_alignment_frames=0,
            acoustic_peak_bytes=acoustic_meter.peak_bytes,
            alignment_peak_bytes=align_meter.peak_bytes,
            total_valid_frames=T, window_valid_frames=window_frames,
            batched_single_forward=batched_single_forward,
            memory_breakdown={"dtype_bytes": _DT_BYTES, "expanded_length_U": U,
                              "note": "Viterbi 终止状态不可达"})

    # ------------------------------------------------------------------
    # 阶段 B：逆序窗口回溯。每窗从边界检查点重算 Viterbi（带回溯选择），
    # 只保留当前窗口的 A/choice 两张 (n, U) 表；不保存整段路径表。
    # ------------------------------------------------------------------
    # 最终路径写入一个 int8 张量（U≤65，状态恒在 0..64）并计入对齐记账，
    # 避免使用未记账的 Python 整数列表。
    path_tensor = torch.empty((T,), dtype=torch.int8)
    path_bytes = path_tensor.numel()          # int8 = 1 字节/帧
    align_meter.add(path_bytes)
    cur_u = final_u
    for w in range(n_win - 1, -1, -1):
        s = starts[w]
        n = window_frames[w]
        if batched_logp is not None:
            logp = batched_logp[s:s + n]
        elif n_win == 1:
            logp = kept_logp                              # 前向期保留的唯一窗口输出
        else:
            logp = _head_forward(rec.features[s:s + n], head, acoustic_meter,
                                 f"rec {rec.rec_id} recompute window {w}")
            head_calls += 1
            recomputed_frames += n
        E = gather_emissions(logp, z)
        A = torch.empty((n, U), dtype=_DT)
        choice = torch.empty((n, U), dtype=torch.int8)
        # 表驻留：A（分数）+ choice（回溯记录，int8）+ E（发射表）+ 行递推临时量
        table_bytes = ((A.numel() + E.numel()) * _DT_BYTES
                       + choice.numel() + 4 * U * _DT_BYTES)
        align_meter.add(table_bytes)
        row_prev = _virtual_prev(U) if w == 0 else checkpoints[w - 1]
        try:
            for t in range(n):
                a_t, c_t = viterbi_row_with_choice(row_prev, E[t], jdm)
                A[t] = a_t
                choice[t] = c_t
                row_prev = a_t
            # 重算一致性复核：同输入同操作，float64 下窗口末端向量必须与阶段 A
            # 的边界检查点（末窗则与最终分行）逐位相等——无需额外声学头前向。
            if w == n_win - 1:
                assert float(A[-1, final_u].item()) == float(final_score.item()), (
                    f"录音 {rec.rec_id} 末窗重算分数与前向不一致")
            else:
                assert torch.equal(A[-1], checkpoints[w]), (
                    f"录音 {rec.rec_id} 窗口 {w} 重算边界与检查点不一致")
            # 窗口内逆序回溯；合法路径首帧必从状态 0/1 出发。
            # 关键：回溯到窗口首帧（t=0）且不是第一个窗口时，还要再应用一次
            # 首帧选择——其前驱位于上一窗口末端的边界检查点帧（s-1），否则
            # 交给上一窗口的结束状态会错位一帧。
            u = cur_u
            for t in range(n - 1, -1, -1):
                path_tensor[s + t] = u
                if t > 0:
                    u = max(0, u - int(choice[t, u].item()))
                elif w > 0:
                    u = max(0, u - int(choice[0, u].item()))
            cur_u = u
        finally:
            align_meter.remove(table_bytes)
        if batched_logp is None and n_win > 1:
            _release(logp, acoustic_meter)
        del A, choice, E, logp

    path_states = [int(x) for x in path_tensor.tolist()]
    align_meter.remove(path_bytes)
    del path_tensor

    if kept_logp is not None:
        _release(kept_logp, acoustic_meter)
    align_meter.remove(boundary_bytes)
    assert cur_u in (0, 1), f"录音 {rec.rec_id} 路径首状态 {cur_u} 非法（应为 0 或 1）"

    intervals = _traceback_to_intervals(path_states, rec.targets)
    for iv in intervals:
        assert 0 <= iv["start_frame"] < iv["end_frame"] <= T, (
            f"录音 {rec.rec_id} 目标位 {iv['target_position']} 区间非法 {iv}")
    breakdown = {
        "dtype": "float64",
        "dtype_bytes": _DT_BYTES,
        "expanded_length_U": U,
        "window_count": n_win,
        "window_valid_frames": window_frames,
        "boundary_checkpoint_bytes": boundary_bytes,
        "max_forward_valid_frames": max(window_frames),
        "max_forward_valid_frames_limit": MAX_FORWARD_FRAMES,
        "acoustic_output_peak_note": "任何时刻驻留的声学输出至多覆盖 64 个有效帧",
        "alignment_budget_bytes": ALIGNMENT_BUDGET_BYTES,
        "batched_single_forward": batched_single_forward,
        "acoustic_output_peak_bytes": int(acoustic_meter.peak_bytes),
        "alignment_peak_accounting": (
            "对齐峰值=窗口边界检查点 + 单窗 Viterbi 分数表(A,float64) + "
            "回溯选择表(choice,int8) + 最终路径张量(int8,T 帧) + 发射表(E,float64) "
            "+ 行递推临时量；全程不保留整段 DP 表，任一时刻只驻留当前窗口的表"),
    }
    peak = int(align_meter.peak_bytes)
    assert peak <= ALIGNMENT_BUDGET_BYTES, (
        f"对齐状态峰值 {peak} B 超过预算 {ALIGNMENT_BUDGET_BYTES} B")
    return AlignOutcome(
        legal=True, reason=None, score=float(final_score.item()),
        intervals=intervals, head_forward_calls=head_calls,
        recomputed_alignment_frames=recomputed_frames,
        acoustic_peak_bytes=int(acoustic_meter.peak_bytes),
        alignment_peak_bytes=peak, total_valid_frames=T,
        window_valid_frames=window_frames,
        batched_single_forward=batched_single_forward,
        memory_breakdown=breakdown, path_states=path_states)


# ---------------------------------------------------------------------------
# 批量编排：双录音合批优化 + 逐录音对齐
# ---------------------------------------------------------------------------
def run_batch_alignment(raw: Any) -> dict[str, Any]:
    head, recs = normalize_batch_request(raw)
    V, D = int(head.weight.shape[0]), int(head.weight.shape[1])

    # 合法性预检（决定哪些录音参与合批；非法录音不做前向、只报原因）
    legal_flags = [int(r.features.shape[0]) >= minimum_required_frames(r.targets)
                   for r in recs]
    legal_recs = [r for r, ok in zip(recs, legal_flags) if ok]

    shared_meter = PeakMeter()
    total_head_calls = 0
    batched_logps: dict[int, torch.Tensor] = {}
    batched_indices: set[int] = set()

    # 题目指定的唯一合批情形：恰两条可对齐录音且合计有效帧 ≤ 64
    if (len(legal_recs) == 2
            and sum(int(r.features.shape[0]) for r in legal_recs) <= MAX_FORWARD_FRAMES):
        i0 = recs.index(legal_recs[0])
        i1 = recs.index(legal_recs[1])
        feat = torch.cat([legal_recs[0].features, legal_recs[1].features], dim=0)
        logp_batch = _head_forward(feat, head, shared_meter,
                                   "batched pair single forward (2 recordings)")
        total_head_calls += 1
        t0 = int(legal_recs[0].features.shape[0])
        batched_logps[i0] = logp_batch[:t0]
        batched_logps[i1] = logp_batch[t0:]
        batched_indices = {i0, i1}

    results: list[dict[str, Any]] = []
    sum_recomputed = 0
    max_acoustic_peak = shared_meter.peak_bytes
    max_alignment_peak = 0
    for idx, rec in enumerate(recs):
        if not legal_flags[idx]:
            outcome = align_recording(rec, head)  # 预检失败：零前向、只给原因
        elif idx in batched_logps:
            outcome = align_recording(
                rec, head, batched_logp=batched_logps[idx],
                batched_single_forward=True)
            # 合批切片与整批共享驻留；该录音可见的声学峰值按整批驻留口径报告
            outcome.acoustic_peak_bytes = max(
                outcome.acoustic_peak_bytes, shared_meter.peak_bytes)
        else:
            outcome = align_recording(rec, head)
        total_head_calls += outcome.head_forward_calls
        sum_recomputed += outcome.recomputed_alignment_frames
        max_acoustic_peak = max(max_acoustic_peak, outcome.acoustic_peak_bytes)
        max_alignment_peak = max(max_alignment_peak, outcome.alignment_peak_bytes)
        if outcome.legal:
            results.append({
                "recording_id": rec.rec_id,
                "legal_alignment": True,
                "reason": None,
                "log_probability": outcome.score,
                "target_intervals": outcome.intervals,
                "diagnostics": {
                    "total_valid_frames": outcome.total_valid_frames,
                    "padded_frames_skipped": rec.padded_skipped,
                    "window_valid_frames": outcome.window_valid_frames,
                    "head_forward_calls": outcome.head_forward_calls,
                    "recomputed_alignment_frames": outcome.recomputed_alignment_frames,
                    "acoustic_output_peak_bytes": outcome.acoustic_peak_bytes,
                    "alignment_peak_bytes": outcome.alignment_peak_bytes,
                    "batched_single_forward": outcome.batched_single_forward,
                    "memory_breakdown": outcome.memory_breakdown,
                },
            })
        else:
            results.append({
                "recording_id": rec.rec_id,
                "legal_alignment": False,
                "reason": outcome.reason,
                "log_probability": None,
                "target_intervals": [],
                "diagnostics": {
                    "total_valid_frames": outcome.total_valid_frames,
                    "padded_frames_skipped": rec.padded_skipped,
                    "window_valid_frames": [],
                    "head_forward_calls": 0,
                    "recomputed_alignment_frames": 0,
                    "acoustic_output_peak_bytes": 0,
                    "alignment_peak_bytes": outcome.alignment_peak_bytes,
                    "batched_single_forward": False,
                    "memory_breakdown": outcome.memory_breakdown,
                },
            })

    if batched_indices:
        _release(logp_batch, shared_meter)

    return {
        "service": "ctc-batch-forced-alignment",
        "status": "ok",
        "precision": "float64",
        "limits": {
            "max_recordings": MAX_RECORDINGS,
            "max_valid_frames_per_recording": MAX_VALID_FRAMES_PER_REC,
            "max_labels_per_recording": MAX_LABELS_PER_REC,
            "max_forward_valid_frames": MAX_FORWARD_FRAMES,
            "alignment_budget_bytes": ALIGNMENT_BUDGET_BYTES,
        },
        "batch_summary": {
            "recordings_received": len(recs),
            "recordings_legal": int(sum(legal_flags)),
            "recordings_illegal": len(recs) - int(sum(legal_flags)),
            "head_forward_calls": total_head_calls,
            "recomputed_alignment_frames": sum_recomputed,
            "acoustic_output_peak_bytes": int(max_acoustic_peak),
            "alignment_peak_bytes": int(max_alignment_peak),
            "single_forward_batched": bool(batched_indices),
            "shared_acoustic_head": {
                "vocab_size_V": V, "feature_dim_D": D,
                "head_provided": head.provided,
                "deterministic_seed": None if head.provided else head.seed},
        },
        "results": results,
    }


# ---------------------------------------------------------------------------
# 自测参考：整段 Viterbi（不切窗、不受 64 帧限制），独立流程用于对照
# ---------------------------------------------------------------------------
def reference_full_viterbi_path(rec: RecSpec, head: HeadSpec
                                ) -> tuple[float, list[int], list[dict[str, int]]]:
    """整段 Viterbi 的（分数, 展开状态路径, 目标区间）；仅用于交付自测对照。"""
    z = expanded_labels(rec.targets, BLANK_LABEL)
    U = len(z)
    jdm, _ = _jump_masks(z, BLANK_LABEL, _DT)
    with torch.no_grad():
        logp = F.log_softmax(rec.features @ head.weight.t() + head.bias, dim=-1)
    E = gather_emissions(logp, z)
    T = int(rec.features.shape[0])
    choice = torch.empty((T, U), dtype=torch.int8)
    prev = _virtual_prev(U)
    for t in range(T):
        prev, c_t = viterbi_row_with_choice(prev, E[t], jdm)
        choice[t] = c_t
    final_score, final_off = torch.max(torch.stack([prev[U - 2], prev[U - 1]]), dim=0)
    u = int(final_off.item()) + (U - 2)
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = u
        if t > 0:
            u = max(0, u - int(choice[t, u].item()))
    intervals = _traceback_to_intervals(path, rec.targets)
    return float(final_score.item()), path, intervals


def reference_full_viterbi(rec: RecSpec, head: HeadSpec
                           ) -> tuple[float, list[dict[str, int]]]:
    """去掉补齐帧后的整段 Viterbi：一次 head 前向 + 完整 DP 表 + 完整回溯。

    与生产路径共用 :func:`viterbi_row_with_choice` 的递推与同分规则，因此在
    float64 下分数逐位一致、区间完全相同；区别仅在于它保留整段 DP 表，仅用于
    交付自测对照（不参与线上请求路径）。
    """
    score, _path, intervals = reference_full_viterbi_path(rec, head)
    return score, intervals

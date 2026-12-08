# CTC 分块训练核对 / 批量强制对齐接口（FastAPI + CPU PyTorch）

本服务提供两个能力：

1. **分块 CTC 核对**（`POST /verify`）：长录音切块送入线性声学头后，核对
   分块 CTC 的损失与声学头梯度是否与整段训练一致（float64，逐项误差 ≈1e-15）。
2. **批量 CTC 强制对齐**（`POST /align/batch`，本次新增）：一个请求最多 4 条
   录音、共用同一声学头，按录音号返回每条录音**最大概率合法 CTC 路径**的
   对数概率与各目标位的有效帧区间（左闭右开，重字分别成段），并报告受限推理
   下的两项内存峰值、声学头前向次数与重算对齐帧数。

---

# 第一部分：分块 CTC 核对（`/verify`）

长录音切成多块送入线性声学头后，用本服务核对**分块 CTC 的损失与声学头梯度**是否与
**整段训练**一致。两路使用同一组线性声学头初值，默认 float64 计算，损失与 `W/b`
梯度逐项绝对误差 **≈ 1e-15（验收阈值 1e-6）**。

## 1. 核对了什么

- **参考路**：跳过每块块尾补齐帧 → 按时间拼接全部有效帧 → 一次
  `F.log_softmax` + `F.ctc_loss(reduction='sum')` 前向/反传，得到参考损失与
  声学头 `weight/bias` 梯度（与训练组整段做法完全一致）。
- **分块路**：特征块按时间顺序逐块过同一线性头；CTC 展开标签
  `z=[0,y0,0,y1,…,0]`（`0` 为空白）的前向对齐状态（log-α 边界向量）**跨块延续**；
  不拼接整段声学输出；梯度阶段逐块重算该块 α/β 对齐表，用前后向后验系数
  `g[t,c]=∂L/∂logp[t,c]` 构造块内代理标量 `(g·logp_chunk).sum()`，**只让当前块的
  声学头建图反传**并累加梯度，随后立即释放该块反传图——任一时刻至多保留一块声学头
  的反传图。
- **CTC 重复标签规则**：相邻相同目标标签（如 `[3,3]`）在对齐中必须由空白帧隔开
  （DP 中两格跳转仅在相邻目标标签不同时合法；相同标签必须经过中间空白状态）。
  最少有效帧数 = `L + 相邻相同标签对数`；帧数不足时返回 `legal_alignment=false`、
  中文原因与空梯度，并报告参考 CTCLoss 的 inf 判定。
- 响应同时给出**对齐状态峰值字节数** `alignment_state_peak_bytes` 与
  **为求梯度重算的对齐帧数** `recomputed_alignment_frames`（= 2·T：每帧重算 α 行
  与 β/D 行各一次），以及字节记账明细。

## 2. 启动

### 方式 A：Docker Compose（交付要求）

```bash
docker compose up --build        # 首次会安装 CPU 版 torch 与依赖
# 服务监听 http://localhost:8000
curl http://localhost:8000/health
```

健康检查通过后发送随附的「重复标签跨块」请求：

```bash
./examples/send_example.sh
# 或直接：
curl -sS -X POST http://localhost:8000/verify \
  -H 'Content-Type: application/json' \
  --data-binary @examples/repeat_labels_across_chunks.json | python3 -m json.tool
```

也可打开交互式文档：http://localhost:8000/docs （路径 `/verify` 与别名
`/api/ctc/verify` 等价）。

### 方式 B：本地 Python 环境（无 Docker 时用于自测）

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

自测（分块核对 227 项 + 批量对齐 541 项断言，含随机矩阵、独立 `nn.CTCLoss` 参考、
整段 Viterbi 参考（含完整路径逐帧比对）、非法对齐、HTTP 层）：

```bash
./run_tests.sh
# 或分开运行：
python -m app.selfcheck            # 分块核对
python -m app.batch_selfcheck      # 批量强制对齐（--write-expected 刷新期望响应）
```

重新生成示例请求与期望响应：

```bash
python scripts/make_example.py
```

## 3. 请求格式（`POST /verify`）

```json
{
  "blank": 0,
  "precision": "float64",
  "tolerance": 1e-6,
  "targets": [3, 3],
  "head": {
    "weight": [[0.10, -0.21, 0.03, 0.07], "... 共 V 行，每行 D 列（nn.Linear 约定 [V,D]）"],
    "bias":  [0.01, -0.02, "... 共 V 个"]
  },
  "chunks": [
    {"name": "chunk-0", "features": [[...D 个数...], "... 共 rows 行"], "valid_frames": 6},
    {"name": "chunk-1", "features": [[...]], "valid_frames": 6}
  ]
}
```

字段约定与容错：

| 字段 | 说明 |
|---|---|
| `chunks[]` | 按时间排列的特征块；每块 `features` 为 `[行数, D]`，`valid_frames` 为有效帧数，**尾部 `rows-valid_frames` 帧视为补齐跳过**；省略 `valid_frames` 表示全部有效。 |
| `targets` | 整段非空目标标签，整数，取值 `1..V-1`；`0` 专作空白，不得出现在 targets 中。 |
| `head.weight` | 两路共用的声学头初值，PyTorch `nn.Linear` 约定形状 `[V, D]`；也接受 `[D, V]`（自动转置）。`head.bias` 形状 `[V]`，省略则为零偏置。 |
| 省略 `head` | 可用 `seed`（默认 20261208）与 `vocab_size` 确定性生成同一初值供两路使用（便于无 fixture 联调）。 |
| `precision` | `float64`（默认，保证 1e-6）或 `float32`。 |
| 兼容别名 | `feature_chunks/blocks/segments`、`target/labels`、`valid_frames` 顶层列表、`weight/W` 顶层字段等；详见 `app/ctc_chunk.py::normalize_payload`。 |

### 随附样例

- `examples/repeat_labels_across_chunks.json` — **重复标签跨块**主请求：
  targets=`[3,3]`，两个块有效帧 `[6,6]`（原始行数 8/7，分别跳过 2/1 个补齐帧），
  D=4、V=7，固定随机头与特征；期望结论 `passed=true`，最大误差约 `7.3e-15`。
- `examples/expected_response.json` — 该请求的完整实测响应（由 `app.selfcheck
  --write-expected` 生成，含两路全量梯度）。
- `examples/illegal_repeated_labels_too_few_frames.json` — 非法对齐样例：
  targets=`[5,5]` 至少需 3 帧而有效帧仅 2，返回原因与空梯度。
- `examples/send_example.sh` — 一键发送主样例并打印结论。

## 4. 响应要点

```jsonc
{
  "legal_alignment": true,
  "loss": {"chunked_sum": 15.850800310296796, "reference_sum": 15.850800310296796,
           "abs_diff": 0.0},
  "gradients": {
    "weight": {"chunked": [[...]], "reference": [[...]], "shape": [7,4],
               "max_abs_diff": 7.3e-15, "elements_within_tolerance": 28, "elements_total": 28},
    "bias":   { "...": "..." }
  },
  "comparison": {"tolerance": 1e-6, "max_abs_error_overall": 7.3e-15, "passed": true},
  "alignment": {
    "expanded_target_length": 5,
    "alignment_state_peak_bytes": 1136,
    "recomputed_alignment_frames": 24,
    "recompute_breakdown": {"forward_alpha_rows_recomputed": 12,
                            "backward_beta_rows_recomputed": 12},
    "max_concurrent_acoustic_head_backprop_graphs": 1,
    "full_acoustic_output_concatenated_in_chunked_path": false
  }
}
```

非法对齐时 HTTP 仍为 200，体为 `legal_alignment=false`、`reason`（中文原因）、
`loss=null`、`gradients={"weight":[],"bias":[]}`、`comparison=null`，并保留对齐诊断。
请求结构错误返回 HTTP 400。

## 5. 代码结构

```
app/
  main.py          # FastAPI 路由：/health、/、/verify、/api/ctc/verify
  ctc_chunk.py     # 请求归一化、CTC DP、跨块边界消息、逐块重算与梯度累加、参考路、计量
  selfcheck.py     # 交付前自测（python -m app.selfcheck）
scripts/
  make_example.py  # 确定性生成 examples/ 下请求
examples/          # 重复标签跨块请求、非法样例、期望响应、发送脚本
Dockerfile / docker-compose.yml / requirements.txt / .dockerignore
run_tests.sh
REPORT.md          # 交付报告：完成内容、实测结果、余项
```

## 6. 实现要点与正确性依据

- DP 递推与 PyTorch `F.ctc_loss`、暴力枚举所有对齐路径三者在数十个用例上损失完全
  一致（含非法 inf）；自测中另有独立的 `nn.Linear + nn.CTCLoss(sum)` 端到端反传
  参考，分块路 `W/b` 梯度与其最大偏差 ~1e-14。
- 分块边界消息：阶段 A 前向扫描只携带每块末尾 `A` 向量（`K·U` 个 float）；梯度阶段
  逆序处理，用后一块 `C[0]` 作 β 边界重算当前块 `D` 表，用 `a_end[i-1]` 重算 `A`
  表，因此块内每行 DP 与整段 DP 逐行等价。
- 梯度等价性：`L=-logZ`，`∂L/∂logp[t,c]=-Σ_{u:z[u]=c} exp(A+D-logZ)`；把该系数
  作为常数与块内 `log_softmax(head(f_i))` 做代理内积再反传，链式法则给出的正是
  `∂L/∂W、∂L/∂b`，且每块图用完即释放。
- 全程 CPU、默认 float64；未使用 GPU。

---

# 第二部分：批量 CTC 强制对齐（`POST /align/batch`）

标注员按转写在录音中定位逐字片段。本接口在一个请求内接收 **1..4 条录音**，
共用同一组线性声学头，按**录音号**返回每条录音的最大概率合法路径（Viterbi）
的对数概率与每个目标位的有效帧区间（**左闭右开**），相邻相同标签（重字）
分别成段。无合法路径的录音只回报该条原因，其余照常计算。

## 7. 约束与口径

| 约束 | 实现保证 |
|---|---|
| 录音数 | 单请求 1..4 条（超出 400） |
| 单条规模 | 有效帧 ≤ **4096**、目标标签 ≤ **32**（只按有效帧计数，补齐帧不计入） |
| 声学头前向 | 每次最多覆盖 **64 个有效帧**；`app/batch_align.py::_head_forward` 内断言，长录音按时间切 ≤64 帧窗口逐窗前向 |
| 补齐帧 | 块尾 `valid_frames` 之外的行完全不参与（改补齐内容结果不变） |
| 合批 | **当且仅当**恰有两条可对齐录音且合计有效帧 ≤64 时，两条拼一个 batch **只前向一次** |
| 受限推理 | 任一时刻驻留的声学输出最多覆盖 64 个有效帧，不保存整段声学输出 |
| 对齐内存 | 对齐分数表 + 回溯记录 + 临时数组总峰值 **≤ 128 KiB**（运行时断言） |
| 数值 | 全程 **float64**；与去补齐后整段 Viterbi 对照，分数绝对差 ≤1e-6（实测逐位相等、区间一致） |
| 同分规则 | 固定：候选按 `[停留, 前进一格, 前进两格]` 堆叠，`torch.max` 同分取最小下标 |

## 8. 流式 Viterbi 与内存控制

- 展开目标 `z=[0,y0,0,y1,…,0]`（`0` 为空白），长度 `U=2L+1`；相邻相同标签必须
  经空白状态隔开，最少有效帧数 `L + 相邻相同标签对数`。
- **窗口边界检查点 + 回溯重算**：前向扫描每个窗口（≤64 帧）只保留窗口末端的
  Viterbi 边界向量（`(W-1)·U·8` 字节全程驻留），不保留整段 DP 表；回溯阶段
  从检查点逐窗重算该窗的分数表 `A`（float64）与回溯选择表 `choice`（int8），
  任一时刻只驻留当前窗口两张表 + 发射表 + 行递推临时量。
- 单窗口录音（含双录音合批）保留该唯一窗口的声学输出，回溯免重算
  （`recomputed_alignment_frames=0`）；多窗口录音回溯重算全部窗口，
  重算帧数 = 该录音全部有效帧。
- 重算一致性在引擎内断言：重算窗口末端向量与前向检查点 float64 下逐位相等。

## 9. 请求格式（`POST /align/batch`，别名 `/api/ctc/align/batch`、`/ctc/align/batch`、`/batch-align`）

```json
{
  "blank": 0,
  "precision": "float64",
  "head": {
    "weight": [[...共 V 行，每行 D 列（nn.Linear 约定 [V,D]，也接受 [D,V]）...]],
    "bias":  ["...共 V 个，可省略为零偏置"]
  },
  "recordings": [
    {
      "recording_id": "rec-batch-a",
      "targets": [1, 2, 1],
      "chunks": [
        {"name": "c0", "features": [[...D 个数...]], "valid_frames": 14},
        {"name": "c1", "features": [[...]], "valid_frames": 14}
      ]
    }
  ]
}
```

- 录音号字段兼容 `recording_id/rec_id/id/name/utt_id/utterance_id`，必须唯一；
  块字段兼容 `chunks/feature_chunks/blocks/segments/features`，目标兼容
  `targets/target/labels/target_labels/transcription`。
- 省略 `head` 时可用 `seed`（默认 20261208）与 `vocab_size` 确定性生成。
- 仅接受 float64；请求结构错误返回 HTTP 400，单条无合法路径不影响其它录音。

## 10. 响应要点

```jsonc
{
  "service": "ctc-batch-forced-alignment",
  "precision": "float64",
  "limits": {"max_recordings": 4, "max_valid_frames_per_recording": 4096,
             "max_labels_per_recording": 32, "max_forward_valid_frames": 64,
             "alignment_budget_bytes": 131072},
  "batch_summary": {
    "recordings_received": 2, "recordings_legal": 2, "recordings_illegal": 0,
    "head_forward_calls": 1,                 // 声学头前向次数
    "recomputed_alignment_frames": 0,        // 回溯期重算的对齐帧数
    "acoustic_output_peak_bytes": 8352,      // 实测峰值 1：声学输出驻留
    "alignment_peak_bytes": 3584,            // 实测峰值 2：对齐分数/回溯/临时数组
    "single_forward_batched": true
  },
  "results": [
    {
      "recording_id": "rec-batch-a",
      "legal_alignment": true,
      "reason": null,
      "log_probability": -57.80964707011556, // 最大概率合法路径的对数概率
      "target_intervals": [                  // 左闭右开 [start_frame, end_frame)
        {"target_position": 0, "label": 1, "start_frame": 1, "end_frame": 2}
      ],
      "diagnostics": {"total_valid_frames": 28, "padded_frames_skipped": 6,
                      "window_valid_frames": [28], "head_forward_calls": 0,
                      "recomputed_alignment_frames": 0,
                      "acoustic_output_peak_bytes": 8352,
                      "alignment_peak_bytes": 3584,
                      "batched_single_forward": true,
                      "memory_breakdown": {"...": "窗口/检查点/记账口径明细..."}}
    }
  ]
}
```

非法录音返回 `"legal_alignment": false`、中文 `reason`、`log_probability=null`、
`target_intervals=[]`，且该条不产生声学头前向。

## 11. 随附批量样例（`examples/`）

| 文件 | 内容 | 实测结论 |
|---|---|---|
| `batch_align_basic.json` | 2 条可对齐录音，28+30=58 有效帧（≤64），含重字与补齐 | `head_forward_calls=1`（合批一次），重算 0 帧 |
| `batch_align_long.json` | 2 条长录音 200 / 70 有效帧，窗口 64+64+64+8 与 64+6 | 前向 12 次，重算 270 帧，对齐峰值 12,784 B |
| `batch_align_illegal.json` | 3 条录音中 1 条 `[6,6]` 仅 2 帧（需 3 帧） | 只报该条原因；两合法条仍合批一次 |
| `batch_align_expected_response.json` | 合批样例的完整实测响应 | 由 `app.batch_selfcheck --write-expected` 生成 |
| `send_batch_examples.sh` | 一键发送三个样例并打印关键结论 | `./examples/send_batch_examples.sh` |

重新生成样例：`/tmp/ctc-venv/bin/python scripts/make_batch_examples.py`。

## 12. 自测覆盖（`app/batch_selfcheck.py`，541 项断言）

- 流式 Viterbi vs 去补齐后**整段 Viterbi 参考**：单标签/最小帧数/重字/三重重复/
  多块/随机用例/上限 T=4096、L=32，分数逐位相等（绝对差 0.0 ≤1e-6）、
  **目标区间与完整展开状态路径逐帧一致**（路径级比对可捕获窗口边界回溯错位）；
- 切块方式、补齐内容（零填充/999/12345）、录音顺序三种不变性，按录音号结果照旧；
- 合批边界：合计 58/64 合批一次，65 不合批；4 条不合批；2 合法+1 非法仍合批一次；
- 前向次数与重算帧数公式（单窗 1 次/0 重算；多窗 2W 次/T 帧重算）；
- 每次前向 ≤64 有效帧（引擎断言）、对齐峰值 ≤128 KiB（引擎断言）、
  上限 4097 有效帧/33 标签/5 条录音/含空白标签/float32 均 400；
- 固定同分规则下重复请求逐字节相同；FastAPI TestClient 与真实 uvicorn 进程端到端。

## 13. 代码结构（新增部分）

```
app/
  batch_align.py       # 批量请求归一化、受限流式 Viterbi、检查点回溯、合批编排、计量与断言、整段参考
  batch_selfcheck.py   # 批量对齐交付自测（python -m app.batch_selfcheck）
scripts/
  make_batch_examples.py  # 确定性生成 examples/ 下三个批量样例
examples/
  batch_align_*.json 与 send_batch_examples.sh
```

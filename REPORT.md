# 交付报告：长录音分块 CTC 核对 + 批量 CTC 强制对齐接口

- 交付时间：2026-12-08（v1.1，在原分块核对服务上新增批量强制对齐）
- 技术栈：FastAPI 0.165.2 + Uvicorn 0.56.0 + CPU PyTorch 2.15.0+cpu（Python 3.11，x86_64）
- 启动方式：`docker compose up --build`（宿主 8000 端口）；本地等价验证用 venv + uvicorn
- 验收指标：
  - 分块核对路 vs 整段 `CTCLoss(sum)`：损失/梯度逐项绝对误差 ≤1e-6，实测 ~7.3e-15；
  - 批量对齐流式 Viterbi vs **去补齐后整段 Viterbi**：分数绝对差 ≤1e-6（实测 **0.0 逐位相等**）、
    目标区间与**完整展开状态路径逐帧一致**。
- 自测：分块核对 **227** 项 + 批量对齐 **541** 项断言全部通过；pytest 7 项全过。

---

# 第一部分（既有）：分块 CTC 损失/梯度核对接口

## 一、完成内容

### 1. 可运行的核对服务（`app/`）

- `app/main.py`：FastAPI 应用。
  - `GET /health`：服务/ torch 版本/线程数健康检查（Compose healthcheck 使用）。
  - `GET /`：服务说明与端点列表；`/docs` 提供 Swagger。
  - `POST /verify`（别名 `/api/ctc/verify`、`/ctc/verify`、`/api/verify`）：执行核对。
  - 请求结构错误返回 400；无合法对齐返回 HTTP 200 且 `legal_alignment=false`。
- `app/ctc_chunk.py`：核心引擎，纯 CPU/torch 实现，含
  - 宽容的请求归一化（`chunks/feature_chunks/blocks/...`、`targets/labels/...`、
    `head.weight` 的 `[V,D]` 与 `[D,V]` 两种约定、顶层 `valid_frames`、省略 head 时按
    `seed` 确定性生成同一初值等）；
  - CTC 展开标签 `z=[0,y0,0,y1,…,0]`（`U=2L+1`）的 log 空间前向/后向 DP（向量化行递推），
    递推语义与 PyTorch CTC、暴力枚举对齐三方一致；
  - **跨块对齐延续**：阶段 A 前向扫描只携带每块末尾 log-α 边界向量；梯度阶段逆序处理，
    用后一块 `C[0]` 作 β 边界重算当前块 α/β 表；
  - **分块梯度等价**：由前后向表得逐帧系数 `g[t,c]=∂L/∂logp[t,c]`，对当前块构造
    `(g·log_softmax(head(f_chunk))).sum()` 代理标量并 `autograd.grad`，逐块累加
    `W/b` 梯度后立即释放该块图——代码中每次迭代只新建一块的头图，
    `autograd.grad` 默认释放图，响应回传 `max_concurrent_acoustic_head_backprop_graphs=1`
    与 `full_acoustic_output_concatenated_in_chunked_path=false`；
  - 参考路：有效帧拼接后一次 `log_softmax + F.ctc_loss(reduction='sum')` 前向/反传；
  - 合法性判定与中文原因（含最少帧数公式 `L + 相邻相同标签对数`）；
  - 对齐状态字节计量 `AlignmentMemoryMeter` 与重算帧计数。
- `app/selfcheck.py`：227 项断言的交付自测（`python -m app.selfcheck [--write-expected]`）。

### 2. Docker Compose 交付（仓库根）

- `Dockerfile`：`python:3.11-slim-bookworm` + `libgomp1`（CPU torch OpenMP 依赖），
  先从 PyTorch CPU 索引安装实测同版本 `torch==2.15.0+cpu`，再装 `requirements.txt`
  （fastapi/pydantic/uvicorn/httpx 钉版本），内置 `HEALTHCHECK`，
  `CMD uvicorn app.main:app --host 0.0.0.0 --port 8000`。
- `docker-compose.yml`：服务 `ctc-chunk-verify`，端口 `8000:8000`，
  `CTC_TORCH_THREADS=4`，带 healthcheck 与 `restart: unless-stopped`。
- `.dockerignore`、`requirements.txt`、`run_tests.sh`。

### 3. 重复标签跨块 API 请求与证据（`examples/`）

- `repeat_labels_across_chunks.json`：**题目要求的附样例**。
  - `targets=[3,3]`（相邻重复标签，对齐中必须有空白帧隔开）；
  - 两个按时间排列的块：块 0 原始 8 行、`valid_frames=6`（跳 2 补齐帧），
    块 1 原始 7 行、`valid_frames=6`（跳 1 补齐帧），总有效帧 T=12；
  - D=4、V=7，随请求携带两路共用的确定性线性头 `weight[7,4]` 与 `bias[7]`；
  - 重复标签的 CTC 对齐状态跨越两块边界延续。
- `expected_response.json`：该请求的完整实测响应（含两路全量梯度与逐项误差）。
- `illegal_repeated_labels_too_few_frames.json`：无合法对齐样例（`[5,5]` 至少 3 帧，
  实际 T=2）。
- `send_example.sh`：一键 curl 发送主样例并打印核对结论。
- `scripts/make_example.py`：确定性重新生成上述请求。
- `tests/test_ctc_verify.py`：pytest 回归入口；`tests/selfcheck_output.log`：最终自测日志。
- `README.md`：接口契约、启动方式、算法与口径说明。

---

## 二、实测结果

### 1. 交付自测（最终代码，`./run_tests.sh`）

```
SELF-CHECK ALL PASSED: 227 checks   (exit 0)
主样例最大绝对误差: loss=0.000e+00 dW=7.327e-15 db=1.776e-15
主样例对齐峰值字节: 1136；重算对齐帧数: 24
```

覆盖：

- 主样例及 18 个构造/随机用例（单标签 T=1、不同标签最小 T=L、重复对最小帧、
  三重重复、3/4 块切分、长目标 L=48 含多组重复、seeded 随机目标/切块/补齐）；
- 每个合法用例都与**独立评分参考** `nn.Linear + nn.CTCLoss(reduction='sum')`
  端到端反传得到的 `weight.grad/bias.grad` 比较，偏差均在 ~1e-14；
- 补齐不变性：同一有效数据增加 6 个补齐行后，损失差 0、W 梯度最大差 0；
- 字段别名与 `(D,V)` 权重约定：误差 2.2e-16；
- float32 路径样例最大误差 7.15e-7（仍 < 1e-6；接口默认 float64 以保证余量）；
- 非法对齐：样例返回原因「…相邻相同标签 1 对…至少需要 3 个有效帧…T=2」、
  `gradients={"weight":[],"bias":[]}`、`recomputed_alignment_frames=0`、
  峰值字节 440，且参考 `F.ctc_loss` 前向为 inf，判定一致；
  `[1,1,1]` 仅 1 帧返回「至少需要 5」；
- FastAPI `TestClient`：`/health` 200、`POST /verify` 主样例 200 且 `passed=true`、
  `/api/ctc/verify` 非法样例 200 `legal_alignment=false`、targets 含 0 与空 chunks
  均 400。

DP 正确性的独立验证（开发期原型，`/tmp/ctc-work/proto_ctc2.py`）：在 14 组
`(目标, 帧数)` 上，自实现 DP 损失与**暴力枚举全部对齐路径**、与 `F.ctc_loss`
三者完全相同（非法情形同为 inf），前向/后向 `logZ` 一致性 ~1e-16。

### 2. 真实 HTTP 进程实测（uvicorn，非仅 TestClient）

以 `/tmp/ctc-venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
启动后：

- `GET /health` → 200：`{"status":"ok","torch":"2.15.0+cpu","device":"cpu",...}`；
- `POST /verify` + `examples/repeat_labels_across_chunks.json` → HTTP 200，
  响应 3585 字节，耗时 ~0.045 s：
  - `loss.chunked_sum = loss.reference_sum = 15.850800310296796`，`abs_diff = 0.0`；
  - `max_abs_weight_grad_error = 7.33e-15`，`max_abs_bias_grad_error = 1.78e-15`；
  - 28/28 个 W 元素、7/7 个 b 元素在 1e-6 内；`comparison.passed = true`；
  - `alignment_state_peak_bytes = 1136`，`recomputed_alignment_frames = 24`
    （T=12，α/β 各重算 12 行），`expanded_target_length U=5`；
- `POST /api/ctc/verify` + 非法样例 → 200，原因与空梯度符合预期；
- `GET /docs` → 200，`/openapi.json` 列出 4 个 POST 路径；
- `examples/send_example.sh` 实跑成功并打印 `passed: True max_abs_error: 7.33e-15`；
- 新增 4 个路由别名经 TestClient 逐一验证均 200 且 passed。
- 实测后已停止该临时 uvicorn 进程，8000 端口释放，避免与 Compose 端口映射冲突。

### 3. 规模/性能与内存边界抽测

| 用例 | T / L / U / V·D / 块数 | 耗时 | 最大误差 | 对齐峰值字节（记账口径） |
|---|---|---|---|---|
| 均衡大块矩阵 | 240 / 48 / 97 / 32·16 / 8 | 0.29 s | 1.8e-12 | 83,728（单张整段 α 表为 186,240） |
| 倾斜分块 200+40 | 240 / 48 / 97 / 32·16 / 2 | 0.16 s | 2.0e-12 | 518,352（随最大块 200 行增长） |
| 长目标 | 260 / 200 / 401 / 31·8 / 4 | 0.25 s | 3.2e-13 | 654,512 |

记账口径：峰值 = 跨块驻留的 K 个边界向量（`K·U·8`）+ 梯度阶段最大块同时驻留的
`A/D/E/g_i` 表字节（含 dtype 字节与行递推临时量），明细见响应
`alignment.memory_breakdown`。结构约束（不拼接整段声学输出、任一时刻仅一块头图）
由代码路径保证并在响应中回传标志。

### 4. Docker 配置核对

- `docker-compose.yml` 已用 PyYAML 解析，服务/端口/健康检查结构正确；
- `Dockerfile` 中 `torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu`
  与本地成功安装并实测的版本/索引一致（pip 可解析）；`requirements.txt` 钉版本均为
  本地实测组合；全部 Python 文件 `py_compile` 通过。

---

## 三、余项与限制（如实说明）

1. **本沙箱没有 Docker CLI / daemon / `/var/run/docker.sock`**（`which docker` 为空、
   无 sudo），因此未能在本机实际执行 `docker compose build/up`。Compose/Dockerfile
   按标准写法编写并做了 YAML/依赖解析核对；应用已在**完全相同的依赖版本**下用
   venv + uvicorn 完成真实 HTTP 实测。交付环境中执行 `docker compose up --build`
   后运行 `./examples/send_example.sh` 即可复核；若构建环境无法访问
   download.pytorch.org / PyPI，需准备对应 wheel 缓存或镜像源。
2. 请求 JSON 模式是依据任务描述设计的规范契约（仓库初始提交为空归档、无平台测试
   脚手架）；已对常见字段命名做别名容错并提供 4 个等价路径。若评测方有既定 schema，
   适配集中在 `app/ctc_chunk.py::normalize_payload` 与 `app/main.py` 路由装饰器。
3. 数值默认 float64；float32 在抽测用例上误差 ~7e-7（满足 1e-6 但余量小于 float64），
   对极大/极长请求如需 float32 建议仍以本接口返回的 `comparison` 为准。
4. `alignment_state_peak_bytes` 是本实现的显式记账值（不同参考实现数值不同），
   可复核公式与明细；它度量对齐 DP 状态而非声学头反传图（后者由“逐块建图/释放”
   结构与 `max_concurrent_acoustic_head_backprop_graphs=1` 保证）。
5. 服务为内网核对工具，未加鉴权/限流；未做高并发压测（FastAPI 同步路由在线程池
   执行，torch 默认 4 线程，可用 `CTC_TORCH_THREADS` 调整）。
6. 按约定未自行创建 git commit；全部交付物位于 `/workspace` 工作树（未跟踪新文件），
   现有分支 `main` 与 `redo/b7610e98-...` 均指向同一个空的初始归档提交。

---

## 四、复现实验命令（第一部分）

```bash
# 自测（不需要 Docker）
/tmp/ctc-venv/bin/python -m app.selfcheck            # 或 ./run_tests.sh（含两套自测）
# pytest 入口（需 pip install pytest）
pytest -q tests/test_ctc_verify.py
# 服务 + 样例
uvicorn app.main:app --host 0.0.0.0 --port 8000     # 在 /workspace 下
./examples/send_example.sh
# 交付启动
docker compose up --build
```

---
---

# 第二部分（本次新增）：批量 CTC 强制对齐接口 `POST /align/batch`

## 五、需求对照与完成内容

| 需求 | 落地方式 |
|---|---|
| 共用声学头、最多 4 条录音，各含录音号/原格式特征块/目标 | `recordings[1..4]`，顶层一个 `head`（`[V,D]`，兼容 `[D,V]`、可省偏置/可 seed 生成）；录音号字段多别名且强制唯一 |
| 每条至多 4096 有效帧、32 个标签 | 归一化即校验并 400；**只按有效帧计数**，补齐帧不计（4096 有效+128 补齐接受，4097 有效拒绝） |
| 按录音号返回最大概率合法路径对数概率 + 各目标位有效帧区间（左闭右开），重字分开 | log 空间 Viterbi；区间 `[start_frame, end_frame)`；重字对应不同展开状态，天然分段 |
| 无合法路径只报该条原因，其余照算 | 最少帧数预检（`L+相邻同标签对数`），非法条零前向、中文原因、空区间；其它条正常返回 |
| 声学头每次前向最多 64 帧，补齐帧不参与 | 唯一入口 `_head_forward` 内 `assert 行数≤64`；长录音按有效帧切 ≤64 窗逐窗前向 |
| 仅两条可对齐且合计 ≤64 有效帧时只前向一次 | 编排层命中即把两条拼成一个 batch 做 1 次前向，切片共享；边界 58/64 合批、65 不合批均有实测 |
| 受限声学输出同时最多覆盖 64 有效帧 | 不保存整段输出；单窗输出用完即释放（单窗/合批保留的输出也只覆盖 ≤64 帧） |
| 对齐分数/回溯/临时数组总峰值 ≤128 KiB | 检查点流式 Viterbi，引擎内 `assert peak≤131072`；最坏 T=4096/U=65 实测 **109,656 B**（裕量 21,416 B） |
| 报告两项实测峰值、前向次数、重算帧数 | `acoustic_output_peak_bytes`、`alignment_peak_bytes`、`head_forward_calls`、`recomputed_alignment_frames`，批次级与每条级均给出 |
| float64；与去补齐整段 Viterbi 对照，分差 ≤1e-6、区间一致、同分固定规则 | 全程 float64；固定同分规则（停留>前进一格>前进两格，`torch.max` 取小下标）；自测分数差 **0.0**、区间与完整路径逐帧一致 |
| 改切块/补齐内容/录音顺序，按录音号结果照旧 | 三类不变性均有断言；有效帧拼接后与切块方式无关，输出按 `recording_id` 标识 |
| Docker Compose 启动，附合批/长录音/非法请求 | 既有 Compose 直接承载新路由；新增 3 个样例 + 期望响应 + 发送脚本 |

新增/改动文件：

- `app/batch_align.py`（新）：请求归一化、Viterbi 原语、**窗口边界检查点 + 回溯重算**
  的流式对齐、双录音合批编排、两个计量器与预算断言、整段 Viterbi 参考。
- `app/batch_selfcheck.py`（新）：541 项断言的交付自测。
- `app/main.py`（改）：新增 `/align/batch` 及 3 个别名路由，400 映射，版本升至 1.1.0。
- `scripts/make_batch_examples.py`（新）；`examples/batch_align_*.json`、
  `batch_align_expected_response.json`、`send_batch_examples.sh`（新）。
- `tests/test_ctc_verify.py`、`run_tests.sh`、`README.md`、本报告（改）。

## 六、关键算法：检查点流式 Viterbi

展开目标 `z=[0,y0,0,y1,…,0]`，`U=2L+1`。每帧允许停留/前进一格/前进两格（两格跳转
仅在相邻目标标签不同时合法，重字必须经过空白）。

- **阶段 A 前向**：按有效帧切 ≤64 帧窗口，逐窗 Viterbi；每窗只保留末端边界向量
  （共 `(W-1)·U·8` 字节检查点），不落整段 DP 表。
- **阶段 B 回溯**：从终止状态逆序处理窗口，用对应检查点**重算**该窗的分数表 `A`
  （float64）与回溯选择表 `choice`（int8），任一时刻只驻留当前窗的表；重算末端
  与检查点逐位相等有断言。最终状态路径写入全程驻留的 int8 张量（`U≤65`，1 字节/帧，
  最多 4096 B）并计入对齐峰值记账。
- **修复的关键缺陷（开发期自测捕获）**：窗口边界回溯时，除窗内各帧外，窗首帧还需
  再应用一次首帧选择（前驱在上一窗末端帧）。漏掉它时前向分数仍正确，但边界帧发生
  状态跳变会回溯出次优路径——分数不变而区间错。加入「完整展开状态路径逐帧比对
  整段参考」后该类问题可被直接测出；修复后所有用例路径逐帧一致。
- 单窗（含合批）保留唯一窗输出，回溯免重算（重算帧数 0）；多窗回溯重算全部窗口，
  重算帧数 = 该录音全部有效帧。

## 七、实测结果

### 1. 自测（`./run_tests.sh`，两套共 768 项断言，整机约 12.6 s）

```
SELF-CHECK ALL PASSED: 227 checks          # 分块核对（回归无影响）
BATCH SELF-CHECK ALL PASSED: 541 checks    # 批量对齐
合批样例前向次数: 1；长录音批量前向次数: 12，重算帧数: 270
声学输出峰值(max): 9216 B；对齐状态峰值(max): 12784 B (预算 131072 B)
pytest：7 passed
```

覆盖要点：单标签 T=1、最小帧数、重字/三重重复、多块、跨 64 帧边界、14 组 seeded
随机用例、上限 T=4096/L=32；每个合法用例都与整段 Viterbi 做**分数 + 区间 + 完整
状态路径**三重比对；切块/补齐（0、999、12345）/录音顺序不变性；合批边界（58、64、
65）、4 条不合批、2 合法+1 非法仍合批一次；固定同分时重复请求逐字节相同；
4097 有效帧/33 标签/5 条录音/含 0 标签/float32 全部 400。

### 2. 规模/性能/内存抽测（float64，CPU 4 线程）

| 用例 | T / L / 窗口 W | 前向次数 | 重算帧 | 对齐峰值 | 声学峰值 | 与整段分差 | 区间/路径 | 耗时（中位数） |
|---|---|---|---|---|---|---|---|---|
| 单窗小录音 | 40 / 3 / 1 | 1 | 0 | 5,024 B | 5,760 B | 0.0 | 一致 | 7 ms |
| 中等多窗 | 240 / 32 / 4 | 8 | 240 | 74,600 B | 16,384 B | 0.0 | 一致 | 90 ms |
| 长录音 | 1024 / 30 / 16 | 32 | 1024 | 76,664 B | 12,288 B | 0.0 | 一致 | 328 ms |
| 上限 | 4096 / 32 / 64 | 128 | 4096 | **109,656 B** | 12,288 B | 0.0 | 一致 | 1.4 s |

对齐峰值最坏 109,656 B ≤ 128 KiB（131,072 B），裕量约 21 KiB；声学输出驻留始终
只覆盖单个 ≤64 帧窗口。峰值记账把最终回溯路径也纳入（int8 张量，1 字节/帧）。

### 3. 真实 HTTP 进程实测（uvicorn，非 TestClient）

`/tmp/ctc-venv/bin/python -m uvicorn app.main:app --port 8000` 后，
`./examples/send_batch_examples.sh` 三个样例实测：

- 合批样例（28+30=58 有效帧）：`head_forward_calls=1`、`single_forward_batched=true`、
  重算 0 帧；两条录音分别返回对数概率与左闭右开区间，重字 `[3,3]` 分成 `[0,5)` 与 `[19,24)`。
- 长录音样例（200 与 70 有效帧）：窗口 `[64,64,64,8]`、`[64,6]`，合计前向 12 次、
  重算 270 帧，对齐峰值 12,784 B。
- 非法样例：`rec-ill-c`（`[6,6]` 仅 2 帧）返回中文原因与空区间、零前向；两合法条
  仍合批一次照算。
- 另测：别名路由 200、空请求/重复录音号 400、33 标签/4097 有效帧/5 条/float32 均 400；
  旧 `/verify` 端点回归 `passed=true` 无影响。实测后已停止临时 uvicorn 进程。

## 八、余项与限制（如实说明）

1. **本沙箱无 Docker CLI/daemon/`/var/run/docker.sock`**，未能本机执行
   `docker compose build/up`；Compose/YAML 已解析校验，Dockerfile 经 `COPY app`、
   `COPY examples` 自动包含新代码与样例，依赖版本与本地实测一致。交付环境执行
   `docker compose up --build` 后跑 `./examples/send_batch_examples.sh` 即可复核。
2. 接口仅按要求提供 float64；显式 float32 请求返回 400。
3. 两个峰值为显式记账值（口径在每条 `memory_breakdown` 公开）：声学峰值按
   logits+logp 同形两表的瞬时驻留保守计入；对齐峰值含检查点、当前窗 A/choice/E
   表与行递推临时量，不含特征张量与 Python 列表对象本身的解释器开销。
4. 为满足 128 KiB 预算，多窗录音在回溯期重算全部窗口（前向 W 次 + 重算 W 次），
   上限 T=4096 实测约 1.4 s，属 CPU 离线对齐可接受范围；未做并发压测。
5. 按约定未自行创建 git commit；新文件均在 `/workspace` 工作树。

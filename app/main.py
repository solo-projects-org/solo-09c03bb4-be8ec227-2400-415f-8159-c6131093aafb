"""FastAPI 核对接口：分块 CTC vs 整段 CTCLoss(sum) 参考。

启动（本地自测）：
    /tmp/ctc-venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
或 Docker Compose：
    docker compose up --build
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, FastAPI, HTTPException

from .batch_align import run_batch_alignment
from .ctc_chunk import RequestShapeError, run_verification

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ctc_chunk.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threads = os.environ.get("CTC_TORCH_THREADS")
    if threads:
        try:
            import torch

            torch.set_num_threads(max(1, int(threads)))
            logger.info("torch threads set to %s", threads)
        except Exception as exc:  # noqa: BLE001
            logger.warning("failed to set torch threads: %s", exc)
    yield


app = FastAPI(
    title="CTC 分块核对 / 批量强制对齐接口",
    description=(
        "两个能力：(1) 接收按时间排列的特征块、各块有效帧数与整段非空目标标签"
        "（0 为空白），用同一组线性声学头初值，比较『跨块延续的分块 CTC』与"
        "『去除补齐帧后一次 CTCLoss(reduction=sum) 的前向/反传』的损失和梯度；"
        "(2) 批量 CTC 强制对齐：一个请求最多 4 条录音共用声学头，按录音号返回"
        "最大概率合法路径的对数概率与各目标位有效帧区间（左闭右开，重字分段）。"
    ),
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["meta"])
def health() -> dict[str, Any]:
    import torch

    return {
        "status": "ok",
        "service": "ctc-chunk-verify",
        "version": app.version,
        "torch": torch.__version__,
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
    }


@app.get("/", tags=["meta"])
def root() -> dict[str, Any]:
    return {
        "service": "ctc-chunk-verify",
        "usage": "POST /verify (分块核对) 或 POST /align/batch (批量强制对齐)，JSON 请求体见 examples/。",
        "docs": "/docs",
        "health": "/health",
        "endpoints": [
            "/verify", "/api/ctc/verify", "/ctc/verify", "/api/verify",
            "/align/batch", "/api/ctc/align/batch", "/ctc/align/batch", "/batch-align",
            "/health",
        ],
        "tolerance_default": 1e-6,
    }


@app.post("/verify", tags=["ctc"])
@app.post("/api/ctc/verify", tags=["ctc"])
@app.post("/ctc/verify", tags=["ctc"])
@app.post("/api/verify", tags=["ctc"])
def verify(raw: dict[str, Any] = Body(..., description="分块 CTC 核对请求，见 examples/")) -> dict[str, Any]:
    """执行分块路与参考路的逐项数值核对。

    合法对齐时返回两路损失、W/b 梯度全量数组与逐项误差统计；
    无合法对齐时 ``legal_alignment=false``、``reason`` 说明原因、梯度留空。
    """
    try:
        result = run_verification(raw)
    except RequestShapeError as exc:
        logger.warning("bad request: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - 接口需要把内部错误结构化返回
        logger.exception("verification failed")
        raise HTTPException(status_code=500, detail=f"verification internal error: {exc}") from exc

    if not result.get("legal_alignment", False):
        logger.info("illegal alignment: %s", result.get("reason"))
    else:
        cmp_ = result["comparison"]
        logger.info(
            "verify ok: loss_diff=%.3e dW=%.3e db=%.3e passed=%s peak_bytes=%s recomputed_frames=%s",
            cmp_["max_abs_loss_error"],
            cmp_["max_abs_weight_grad_error"],
            cmp_["max_abs_bias_grad_error"],
            cmp_["passed"],
            result["alignment"]["alignment_state_peak_bytes"],
            result["alignment"]["recomputed_alignment_frames"],
        )
    return result


@app.post("/align/batch", tags=["ctc"])
@app.post("/api/ctc/align/batch", tags=["ctc"])
@app.post("/ctc/align/batch", tags=["ctc"])
@app.post("/batch-align", tags=["ctc"])
def align_batch(raw: dict[str, Any] = Body(..., description="批量 CTC 强制对齐请求，见 examples/")) -> dict[str, Any]:
    """批量 CTC 强制对齐（最多 4 条录音，共用声学头，float64）。

    按录音号返回最大概率合法路径的对数概率与各目标位的有效帧区间
    （左闭右开，重字分别成段）；无合法路径的录音只回报该条原因，其余照算。
    响应汇总声学头前向次数、重算对齐帧数与两项内存实测峰值。
    """
    try:
        result = run_batch_alignment(raw)
    except RequestShapeError as exc:
        logger.warning("bad batch request: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - 接口需要把内部错误结构化返回
        logger.exception("batch alignment failed")
        raise HTTPException(status_code=500, detail=f"batch alignment internal error: {exc}") from exc

    s = result["batch_summary"]
    logger.info(
        "batch align ok: recs=%s legal=%s head_calls=%s recomputed=%s "
        "acoustic_peak=%s align_peak=%s single_forward_batched=%s",
        s["recordings_received"], s["recordings_legal"], s["head_forward_calls"],
        s["recomputed_alignment_frames"], s["acoustic_output_peak_bytes"],
        s["alignment_peak_bytes"], s["single_forward_batched"],
    )
    return result

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

# ---------- クライアント ----------


class ClientRegisterIn(BaseModel):
    name: str
    # 例: {"gpu": "RTX 3060", "vram_gb": 12, "bench_tflops": 4.1, "upload_mbps": 30}
    capabilities: Optional[Dict[str, Any]] = None


class ClientRegisterOut(BaseModel):
    client_id: str
    api_key: str
    status: str  # 登録直後は pending。管理者承認後に approved となり API キーが有効になる


class ClientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    status: str
    capabilities: Optional[Dict[str, Any]]
    trust_score: float
    last_seen: Optional[datetime]


# ---------- タスク ----------


class TaskCreateIn(BaseModel):
    type: str  # preprocess / train / eval / verify
    payload: Dict[str, Any] = Field(default_factory=dict)
    priority: int = 0
    max_attempts: int = 3


class TaskOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    type: str
    payload: Dict[str, Any]
    status: str
    priority: int
    attempts: int
    lease_expires_at: Optional[datetime]


# ---------- 結果 ----------


class ResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    task_id: int
    client_id: str
    base_weight_version: Optional[int]
    metrics: Optional[Dict[str, Any]]
    artifact_path: Optional[str]
    status: str
    created_at: datetime


# ---------- 重み ----------


class WeightVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    version: int
    filename: str
    checksum_sha256: str
    size_bytes: int
    note: Optional[str]
    created_at: datetime


# ---------- 分散学習の run（フェーズ 2） ----------


class RunCreateIn(BaseModel):
    """rounds.create_run の設定。例:
    {"name": "S_fedavg_E1", "preset": "S", "total_tokens": 2949120000,
     "lr": {"peak": 6e-4, "min_ratio": 0.1, "warmup_tokens": 16384000},
     "large": {"batch": 32, "grad_accum": 1, "dtype": "bf16"},
     "small": {"batch": 8, "grad_accum": 4, "dtype": "fp16", "fraction": 16},
     "eval_every_rounds": 5, "eval_max_tokens": 1000000, "deadline_seconds": 3600}"""
    name: str
    preset: str = "S"
    total_tokens: int
    lr: Dict[str, Any] = Field(default_factory=dict)
    large: Dict[str, Any] = Field(default_factory=dict)
    small: Dict[str, Any] = Field(default_factory=dict)
    model: Dict[str, Any] = Field(default_factory=dict)
    ctx: Optional[int] = None
    seed: int = 20260929
    eval_every_rounds: int = 5
    eval_max_tokens: int = 1_000_000
    deadline_seconds: Optional[int] = None
    max_train_shards: int = 0
    max_task_tokens: int = 0  # スモーク用: 1 タスクのトークン範囲の上限


class RunOut(BaseModel):
    id: int
    name: str
    status: str
    preset: str
    current_round: int
    base_version: Optional[int]
    tokens_done: int
    total_tokens: int
    rounds: List[Dict[str, Any]]
    contributions: Dict[str, int]
    evals: List[Dict[str, Any]]
    pending_slices: int


# ---------- ステータス（ダッシュボード用） ----------


class StatusOut(BaseModel):
    tasks: Dict[str, Dict[str, int]]  # {タスク種別: {状態: 件数}}
    clients: List[ClientOut]
    latest_weight: Optional[WeightVersionOut]
    runs: List[RunOut] = Field(default_factory=list)

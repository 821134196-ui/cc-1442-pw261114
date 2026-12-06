"""核心数据结构：任务身份、兼容规格、进程间消息与预留记录。

任务身份 = ``task_id``；每一次换规格 / 重试都会产生新的 ``epoch``（代次）。
所有准入、分配、回收消息都同时携带 ``task_id`` 与 ``epoch``，
资源管理器据此判断一条迟到的回报属于哪个已经死亡的代次。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional

# 两种资源的标准名称，分别由两个独立进程确认
DEVICES = "devices"
MEMORY = "memory"
RESOURCES = (DEVICES, MEMORY)


class TaskState(str, enum.Enum):
    PENDING = "pending"          # 已准入，尚未开始分配
    ALLOCATING = "allocating"    # 正在凑齐两种资源
    RUNNING = "running"          # 两种资源都已到手，任务运行中
    DONE = "done"                # 正常结束并归还资源
    FAILED = "failed"            # 重试耗尽 / 被取消
    ADMISSION_REJECTED = "admission_rejected"  # 租户配额不足，准入阶段拒绝


@dataclass(frozen=True)
class Spec:
    """一个兼容规格：设备与内存的一种比例组合。"""

    name: str
    devices: int
    memory: int


@dataclass(frozen=True)
class Tenant:
    """租户，配额指该租户同时处于 allocating/running 的任务上限。"""

    name: str
    quota: int


@dataclass(frozen=True)
class Task:
    """不可变的任务身份与诉求；运行期状态放在调度器的 TaskRecord 里。"""

    id: str
    tenant: Tenant
    specs: tuple[Spec, ...]
    run_duration: float

    def __post_init__(self) -> None:
        if not self.specs:
            raise ValueError(f"task {self.id} needs at least one spec")


# ---------------------------------------------------------------- 进程间消息

@dataclass(frozen=True)
class ApplyRequest:
    task_id: str
    epoch: int
    resource: str
    amount: int


@dataclass(frozen=True)
class CancelRequest:
    """宣告某个 (task, epoch) 死亡：尚未建立的预留不得建立，已建立的立即释放。"""

    task_id: str
    epoch: int
    resource: str


@dataclass(frozen=True)
class ReleaseRequest:
    """回收一条具体预留，必须携带完整身份；管理器会校验身份是否匹配。"""

    task_id: str
    epoch: int
    resource: str
    amount: int
    reservation_id: str


@dataclass(frozen=True)
class ApplyReply:
    task_id: str
    epoch: int
    resource: str
    ok: bool
    reservation_id: Optional[str] = None
    reason: Optional[str] = None   # capacity | remote-refused | epoch-canceled
    stale: bool = False            # True 表示该代次已被取消，管理器拒绝建立预留


@dataclass(frozen=True)
class CancelReply:
    task_id: str
    epoch: int
    resource: str
    ok: bool
    freed: int = 0


@dataclass(frozen=True)
class ReleaseReply:
    task_id: str
    epoch: int
    resource: str
    reservation_id: str
    ok: bool
    reason: Optional[str] = None


# ---------------------------------------------------------------- 管理器侧记录

@dataclass
class Reservation:
    """资源管理器侧的一条预留，记录它究竟归属于哪个任务的哪个代次。"""

    reservation_id: str
    task_id: str
    epoch: int
    resource: str
    amount: int
    created_at: float


@dataclass
class Allocation:
    """调度器侧持有的一条已确认资源（与管理器侧预留一一对应）。"""

    reservation_id: str
    resource: str
    amount: int
    epoch: int
    granted_at: float


@dataclass
class AuditResult:
    """调度器账本与两个资源管理器账本的交叉核对结果。"""

    balanced: bool
    free: dict                       # resource -> 空闲量
    capacity: dict                   # resource -> 总量
    ownership: list                  # 管理器侧每条预留的实际归属
    phantom: list                    # 调度器以为持有、管理器却没有的预留
    leaks: list                      # 管理器持有、但不属于任何活代次的预留（孤儿资源）

    @property
    def clean(self) -> bool:
        return self.balanced and not self.phantom and not self.leaks

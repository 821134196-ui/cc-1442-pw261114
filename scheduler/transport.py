"""进程边界与消息投递层。

两个资源管理器各自跑在独立的“进程”里（:class:`ManagerActor`，单线程事件循环
+ 队列锁，语义等价于独立进程：没有共享内存，只能通过消息通信）。
:class:`Transport` 负责在进程边界上投递消息，并在边界上注入故障：

- 正常网络延迟（每个资源进程各自的基准延迟）；
- 远端拒绝（进程在建立预留之前直接回 ``remote-refused``，不产生预留）；
- 延迟回报（延迟可被单独拉大，或用事件门控卡住，直到测试放行才送达）；
- 取消先于申请被处理（申请在进入管理器之前被门控，取消消息先到）。

延迟与拒绝都由外部的 :class:`FaultPlan` 显式声明，实验里用固定随机种子生成，
因此两种分配策略跑的是**完全相同**的故障序列，对比才公平。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Callable
from .manager import ResourceManager
from .models import (
    ApplyReply,
    ApplyRequest,
    CancelReply,
    CancelRequest,
    ReleaseReply,
    ReleaseRequest,
)

Key = tuple[str, int, str]  # (task_id, epoch, resource)
Reply = ApplyReply | CancelReply | ReleaseReply
ReplyCb = Callable[[Reply], None]


@dataclass
class FaultPlan:
    base_delays: dict[str, float]
    # 单次消息的额外/绝对延迟覆盖：key -> 延迟
    delays: dict[Key, float] = field(default_factory=dict)
    # 这些申请会被远端进程直接拒绝（在管理器建立预留之前）
    refuse: set[Key] = field(default_factory=set)
    # 回报门控：事件 set 之前，回报压在传输层不送达（制造迟到回报）
    reply_gates: dict[Key, asyncio.Event] = field(default_factory=dict)
    # 申请门控：事件 set 之前，申请进不了资源管理器（制造取消先于申请到达）
    apply_gates: dict[Key, asyncio.Event] = field(default_factory=dict)
    # 可选的确定性故障钩子：按 (task, epoch, resource) 现场决策，
    # 与调度策略路径解耦，保证两种策略命中相同的故障序列
    decide_refuse: Callable[[str, int, str], bool] | None = None
    decide_late: Callable[[str, int, str], bool] | None = None
    late_delay: Callable[[str, int, str], float] | None = None

    def is_refused(self, key: Key) -> bool:
        if key in self.refuse:
            return True
        if self.decide_refuse is not None:
            return self.decide_refuse(key[0], key[1], key[2])
        return False

    def delay_for(self, key: Key) -> float:
        if key in self.delays:
            return self.delays[key]
        if (self.decide_late is not None
                and self.decide_late(key[0], key[1], key[2])):
            return self.late_delay(key[0], key[1], key[2])
        return self.base_delays[key[2]]


class ManagerActor:
    """资源管理器的进程外壳：串行处理进入本进程的所有消息。"""

    def __init__(self, manager: ResourceManager,
                 clock: Callable[[], float]) -> None:
        self.manager = manager
        self.resource = manager.resource
        self._lock = asyncio.Lock()
        self._clock = clock

    async def handle(self, req):
        # 进程内串行：模拟真实进程的消息队列，避免共享状态竞态
        async with self._lock:
            now = self._clock()
            if isinstance(req, ApplyRequest):
                return self.manager.apply(req, now)
            if isinstance(req, CancelRequest):
                return self.manager.cancel_epoch(req, now)
            if isinstance(req, ReleaseRequest):
                return self.manager.release(req, now)
            raise TypeError(f"unknown request {req!r}")


class Transport:
    def __init__(self, fault: FaultPlan,
                 clock: Callable[[], float]) -> None:
        self.fault = fault
        self._clock = clock
        self.actors: dict[str, ManagerActor] = {}
        # 全量消息流水，供测试与场景复现核查
        self.message_log: list[tuple[float, str, object, object]] = []

    def attach(self, actor: ManagerActor) -> None:
        self.actors[actor.resource] = actor

    def send(self, req, on_reply: ReplyCb) -> asyncio.Task:
        """把一条请求发往对应资源进程，回报到达后异步调用 on_reply。"""
        actor = self.actors[req.resource]
        key = (req.task_id, req.epoch, req.resource)
        return asyncio.create_task(self._deliver(actor, req, key, on_reply))

    async def _deliver(self, actor: ManagerActor, req, key: Key,
                       on_reply: ReplyCb) -> None:
        # 申请门控：在进入管理器之前挂起，用于复现“取消先到、申请后到”
        gate = self.fault.apply_gates.get(key)
        if gate is not None and isinstance(req, ApplyRequest):
            await gate.wait()

        if isinstance(req, ApplyRequest) and self.fault.is_refused(key):
            # 远端拒绝：进程决定不接，管理器侧根本不建立预留
            reply = ApplyReply(req.task_id, req.epoch, req.resource,
                               ok=False, reason="remote-refused")
        else:
            reply = await actor.handle(req)

        await asyncio.sleep(self.fault.delay_for(key))

        # 回报门控：回报已经产生，但压在传输层，等外部放行（迟到回报）
        rgate = self.fault.reply_gates.get(key)
        if rgate is not None:
            await rgate.wait()

        self.message_log.append((self._clock(), "reply", req, reply))
        on_reply(reply)

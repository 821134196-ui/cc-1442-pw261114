"""资源管理器：设备进程 / 内存进程各自拥有一个本类实例。

这是纯逻辑、同步的状态机，不做任何等待。所有“进程感”（消息延迟、异步回调、
迟到回报）由 :mod:`scheduler.transport` 在外层模拟，因此本类可以被单测直接驱动。

关键不变量：

1. 已确认预留 + 空闲量 == 总容量（账目守恒）。
2. ``canceled`` 集合里的 (task, epoch) 是已被宣告死亡的代次——它的申请要么
   还在网络上、要么正在被处理，一律不得再建立预留（防止“取消后才成功”）。
3. 释放 / 回收严格校验身份：只认 (task_id, epoch, reservation_id) 三者匹配，
   迟到的回收消息无法释放别人的资源。
"""

from __future__ import annotations

from typing import Optional

from .models import (
    ApplyReply,
    ApplyRequest,
    CancelReply,
    CancelRequest,
    ReleaseReply,
    ReleaseRequest,
    Reservation,
)


class ResourceManager:
    def __init__(self, name: str, resource: str, capacity: int) -> None:
        self.name = name
        self.resource = resource
        self.capacity = capacity
        self.free = capacity
        self.reservations: dict[str, Reservation] = {}
        # 已宣告死亡的代次集合：任务身份 + 代次
        self.canceled: set[tuple[str, int]] = set()
        self._seq = 0

    # ------------------------------------------------------------- 申请
    def apply(self, req: ApplyRequest, now: float) -> ApplyReply:
        assert req.resource == self.resource
        key = (req.task_id, req.epoch)

        # 栅栏 1：该代次已经被取消（取消消息先于申请到达）。
        # 典型时序：调度器放弃旧代次 -> 旧代次的迟到申请才被本进程处理。
        if key in self.canceled:
            return ApplyReply(
                req.task_id, req.epoch, req.resource, ok=False,
                reason="epoch-canceled", stale=True,
            )

        if req.amount > self.free:
            return ApplyReply(
                req.task_id, req.epoch, req.resource, ok=False, reason="capacity",
            )

        self._seq += 1
        rid = f"{self.resource}-{req.task_id}-e{req.epoch}-{self._seq}"
        self.reservations[rid] = Reservation(
            reservation_id=rid,
            task_id=req.task_id,
            epoch=req.epoch,
            resource=self.resource,
            amount=req.amount,
            created_at=now,
        )
        self.free -= req.amount
        return ApplyReply(
            req.task_id, req.epoch, req.resource, ok=True, reservation_id=rid,
        )

    # ------------------------------------------------------------- 宣告代次死亡
    def cancel_epoch(self, req: CancelRequest, now: float) -> CancelReply:
        """取消一个代次：未建立的申请不再建立；已建立的预留立刻释放。"""
        assert req.resource == self.resource
        key = (req.task_id, req.epoch)
        already = key in self.canceled
        self.canceled.add(key)

        freed = 0
        for rid in [r for r, res in self.reservations.items()
                    if (res.task_id, res.epoch) == key]:
            freed += self.reservations.pop(rid).amount
        self.free += freed
        return CancelReply(req.task_id, req.epoch, req.resource,
                           ok=True, freed=freed)

    # ------------------------------------------------------------- 回收
    def release(self, req: ReleaseRequest, now: float) -> ReleaseReply:
        assert req.resource == self.resource
        res = self.reservations.get(req.reservation_id)
        if res is None:
            # 预留已被 cancel_epoch 回收，或从未存在（迟到/伪造的回收）
            return ReleaseReply(req.task_id, req.epoch, req.resource,
                                req.reservation_id, ok=False,
                                reason="not-held")
        # 身份校验：只允许真正的持有者回收，迟到的代次消息不能动别人的资源
        if res.task_id != req.task_id or res.epoch != req.epoch:
            return ReleaseReply(req.task_id, req.epoch, req.resource,
                                req.reservation_id, ok=False,
                                reason="identity-mismatch")
        if res.amount != req.amount:
            return ReleaseReply(req.task_id, req.epoch, req.resource,
                                req.reservation_id, ok=False,
                                reason="amount-mismatch")
        self.reservations.pop(req.reservation_id)
        self.free += res.amount
        return ReleaseReply(req.task_id, req.epoch, req.resource,
                            req.reservation_id, ok=True)

    # ------------------------------------------------------------- 观测
    def held_by(self, task_id: str, epoch: Optional[int] = None) -> int:
        return sum(
            r.amount for r in self.reservations.values()
            if r.task_id == task_id and (epoch is None or r.epoch == epoch)
        )

    def invariant_holds(self) -> bool:
        used = sum(r.amount for r in self.reservations.values())
        return self.free + used == self.capacity and 0 <= self.free <= self.capacity

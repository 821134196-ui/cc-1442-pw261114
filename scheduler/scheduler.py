"""调度器：准入、分配、回收共用同一份任务身份。

身份模型
========
任务 ``task_id`` 全局唯一；每一次“换规格 / 超时重试”都会把该任务的 ``epoch``
加一。设备进程、内存进程看到的每条消息都带 ``(task_id, epoch)``，
因此一个死亡代次的迟到回报无法污染新代次的账本。

两种分配策略
============
- ``lock_both``：全局准入锁内同时向两个进程发起申请，任一被拒/超时就整体
  回滚再试下一个规格。锁在等待两个进程回报期间一直持有，混合负载下会产生
  队头阻塞（后来的任务即使只需要剩余资源也进不来）。
- ``device_first``：先预留稀缺设备，再申请内存；失败立刻释放设备，锁的临界
  区只覆盖账本更新，不跨进程等待。

迟到回报防护
============
栅栏（fencing）开启时：每个申请记录代次，回报到达先比对代次；换规格前显式向
两个进程发送 epoch 取消消息（未建立的预留不得建立，已建立的立即释放）。
``--naive`` 模式关闭栅栏，用同一个 task_id 反复申请，专门复现“连续换规格后
一次迟到回报”导致的幽灵预留 / 资源泄漏。
"""

from __future__ import annotations

import asyncio
import enum
from dataclasses import dataclass, field
from typing import Optional

from .models import (
    DEVICES,
    MEMORY,
    RESOURCES,
    Allocation,
    ApplyReply,
    ApplyRequest,
    CancelRequest,
    AuditResult,
    ReleaseReply,
    ReleaseRequest,
    Spec,
    Task,
    TaskState,
)
from .transport import Reply, Transport


class Strategy(str, enum.Enum):
    LOCK_BOTH = "lock_both"
    DEVICE_FIRST = "device_first"


@dataclass
class TaskRecord:
    task: Task
    state: TaskState = TaskState.PENDING
    epoch: int = 0
    spec_index: int = 0
    # 活代次已确认、且管理器侧仍持有的资源，按资源名索引
    allocations: dict[str, Allocation] = field(default_factory=dict)
    admitted_at: float = 0.0
    started_at: float = 0.0
    finished_at: float = 0.0
    attempts: int = 0
    spec_switches: int = 0
    wait_events: set[asyncio.Event] = field(default_factory=set)
    cancel_event: Optional[asyncio.Event] = None

    @property
    def spec(self) -> Spec:
        return self.task.specs[self.spec_index]


class Scheduler:
    def __init__(
        self,
        managers: dict,
        transport: Transport,
        strategy: Strategy,
        *,
        fenced: bool = True,
        attempt_timeout: Optional[float] = None,
        max_attempts: int = 6,
        clock=None,
    ) -> None:
        self.managers = managers
        self.transport = transport
        self.strategy = strategy
        self.fenced = fenced
        self.attempt_timeout = attempt_timeout
        self.max_attempts = max_attempts
        self._clock = clock or asyncio.get_running_loop().time

        self.records: dict[str, TaskRecord] = {}
        self.tenant_live: dict[str, int] = {}
        # (task_id, epoch, resource) -> 在途申请，用于回报回调匹配
        self._inflight: dict[tuple, "InFlight"] = {}
        self._admission_lock = asyncio.Lock()

        # 指标
        self.metrics = SchedulerMetrics()
        # naive 模式下管理器侧出现、但调度器不再认识的预留（审计证据）
        self.abandoned: list[dict] = []
        # 所有经传输层发出的消息任务，用于审计前静默（quiesce）
        self._transport_tasks: set[asyncio.Task] = set()

    # ============================================================== 准入
    async def admit(self, task: Task) -> bool:
        """准入：只检查租户配额，不触碰资源。返回是否准入成功。"""
        async with self._admission_lock:
            used = self.tenant_live.get(task.tenant.name, 0)
            if used >= task.tenant.quota:
                self.records[task.id] = TaskRecord(
                    task=task, state=TaskState.ADMISSION_REJECTED,
                    admitted_at=self._clock(),
                )
                self.metrics.admission_rejects += 1
                return False
            self.tenant_live[task.tenant.name] = used + 1
            rec = TaskRecord(task=task, admitted_at=self._clock())
            rec.cancel_event = asyncio.Event()
            self.records[task.id] = rec
            self.metrics.admitted += 1
            return True

    def release_tenant_slot(self, task_id: str) -> None:
        tenant = self.records[task_id].task.tenant.name
        self.tenant_live[tenant] = max(0, self.tenant_live.get(tenant, 1) - 1)

    # ============================================================== 任务主循环
    async def run_task(self, task: Task) -> TaskRecord:
        ok = await self.admit(task)
        rec = self.records[task.id]
        if not ok:
            return rec

        rec.state = TaskState.ALLOCATING
        while rec.attempts < self.max_attempts:
            if rec.cancel_event.is_set():
                break
            rec.attempts += 1
            epoch_at_start = rec.epoch
            t0 = self._clock()

            if self.strategy is Strategy.LOCK_BOTH:
                granted = await self._lock_both(rec)
            else:
                granted = await self._device_first(rec)

            if granted:
                if rec.cancel_event.is_set():
                    # 取消与成功回报同时发生：取消优先，立即归还资源
                    await self._release_current(rec)
                    break
                rec.state = TaskState.RUNNING
                rec.started_at = self._clock()
                self.metrics.alloc_wait.append(rec.started_at - rec.admitted_at)
                self.metrics.attempts.append(rec.attempts)
                self.metrics.spec_switches.append(rec.spec_switches)
                await asyncio.sleep(task.run_duration)
                await self._finish(rec)
                return rec

            # 活代次收到拒绝/超时：换下一个兼容规格（同一身份，新代次）。
            # 外部换规格/取消可能已经 bump 过，就不要重复推进代次。
            if rec.epoch == epoch_at_start:
                await self._bump_epoch(rec, reason="retry-next-spec")
                rec.spec_switches += 1

        rec.state = TaskState.FAILED
        rec.finished_at = self._clock()
        self.release_tenant_slot(rec.task.id)
        self.metrics.failed += 1
        return rec

    async def request_switch_spec(self, task_id: str) -> None:
        """外部要求一个正在 ALLOCATING 的任务切换到下一个兼容规格。"""
        rec = self.records[task_id]
        if rec.state is not TaskState.ALLOCATING:
            return
        await self._bump_epoch(rec, reason="external-switch")
        rec.spec_switches += 1
        # 唤醒所有等待回报的协程，让它们按新代次重试
        for ev in rec.wait_events:
            ev.set()

    async def cancel_task(self, task_id: str) -> None:
        """外部取消：宣告当前代次死亡并释放一切，任务终结。"""
        rec = self.records[task_id]
        if rec.state in (TaskState.DONE, TaskState.FAILED,
                         TaskState.ADMISSION_REJECTED):
            return
        rec.cancel_event.set()
        await self._bump_epoch(rec, reason="external-cancel")
        for ev in rec.wait_events:
            ev.set()
        rec.state = TaskState.FAILED
        rec.finished_at = self._clock()
        self.release_tenant_slot(task_id)
        self.metrics.cancelled += 1

    # ============================================================== 策略一：锁齐
    async def _lock_both(self, rec: TaskRecord) -> bool:
        """全局锁内一次性申请两种资源，锁覆盖整个跨进程等待。"""
        t_wait = self._clock()
        async with self._admission_lock:
            self.metrics.lock_wait.append(self._clock() - t_wait)
            t0 = self._clock()
            events = {r: self._apply(rec, r, rec.spec) for r in RESOURCES}
            replies = await asyncio.gather(*(self._await_reply(rec, ev)
                                             for ev in events.values()))
            replies = dict(zip(RESOURCES, replies))

            if all(r is not None and r.ok for r in replies.values()):
                # 两个进程都确认：记录实际分配（身份 = task + 当前 epoch）
                for resource, reply in replies.items():
                    self._record_grant(rec, resource, reply)
                self.metrics.alloc_latency.append(self._clock() - t0)
                return True

            # 任一拒绝/超时：整笔回滚，已经拿到的那一种必须可靠归还
            await self._release_current(rec)
            self._note_live_failure(rec, replies)
            self.metrics.alloc_latency.append(self._clock() - t0)
            return False

    # ============================================================== 策略二：设备优先
    async def _device_first(self, rec: TaskRecord) -> bool:
        """先预留稀缺设备，再申请内存；临界区不跨进程等待。"""
        t0 = self._clock()

        dev_reply = await self._apply_and_wait(rec, DEVICES, rec.spec)
        if dev_reply is None or not dev_reply.ok:
            self._note_live_failure(rec, {DEVICES: dev_reply})
            return False
        self._record_grant(rec, DEVICES, dev_reply)

        mem_reply = await self._apply_and_wait(rec, MEMORY, rec.spec)
        if mem_reply is None or not mem_reply.ok:
            # 设备是稀缺资源：立刻释放，绝不在等待内存时占着不放
            t_hoard = self._clock()
            await self._release_current(rec)
            self.metrics.device_hoard_time.append(self._clock() - t_hoard)
            self._note_live_failure(rec, {MEMORY: mem_reply})
            return False

        self._record_grant(rec, MEMORY, mem_reply)
        self.metrics.alloc_latency.append(self._clock() - t0)
        return True

    async def _apply_and_wait(self, rec: TaskRecord, resource: str,
                              spec: Spec) -> Optional[ApplyReply]:
        t_wait = self._clock()
        async with self._admission_lock:
            self.metrics.lock_wait.append(self._clock() - t_wait)
        ev = self._apply(rec, resource, spec)
        return await self._await_reply(rec, ev)

    # ============================================================== 进程通信
    def _apply(self, rec: TaskRecord, resource: str, spec: Spec) -> asyncio.Event:
        amount = spec.memory if resource == MEMORY else spec.devices
        req = ApplyRequest(rec.task.id, rec.epoch, resource, amount)
        ev = asyncio.Event()
        self._inflight[(rec.task.id, rec.epoch, resource)] = InFlight(
            req=req, event=ev, reply=None, born_at=self._clock(),
        )
        task = self.transport.send(req, self._on_reply)
        self._transport_tasks.add(task)
        task.add_done_callback(self._transport_tasks.discard)
        return ev

    def _on_reply(self, reply: Reply) -> None:
        assert isinstance(reply, ApplyReply)
        key = (reply.task_id, reply.epoch, reply.resource)
        inflight = self._inflight.get(key)
        if inflight is None:
            # 没有任何在途申请认识这条回报：典型的迟到/陈旧回报
            self._handle_stale_reply(reply)
            return
        # 只填充并唤醒；弹出在途条目由等待方 _await_reply 负责，
        # 保证等待方醒来后仍能拿到 reply，不会因时序丢回报。
        inflight.reply = reply
        inflight.event.set()

    async def _await_reply(self, rec: TaskRecord,
                           ev: asyncio.Event) -> Optional[ApplyReply]:
        rec.wait_events.add(ev)
        timeout_task = None
        try:
            waiters = [asyncio.ensure_future(ev.wait())]
            if self.attempt_timeout is not None:
                timeout_task = asyncio.ensure_future(
                    asyncio.sleep(self.attempt_timeout))
                waiters.append(timeout_task)
            done, _ = await asyncio.wait(
                waiters, return_when=asyncio.FIRST_COMPLETED)
            for t in waiters:
                if not t.done():
                    t.cancel()
        finally:
            rec.wait_events.discard(ev)

        if rec.cancel_event.is_set():
            return None

        # 通过 event 找回在途条目（键在创建时即确定）
        key = next((k for k, v in self._inflight.items() if v.event is ev), None)
        if key is None:
            return None
        inflight = self._inflight.pop(key)

        if inflight.reply is not None:
            return inflight.reply
        # 超时/被外部唤醒：申请仍在途，放弃当前代次（bump_epoch 会处理它）
        self.metrics.timeouts += 1
        return None

    # ---------------------------------------------------------- 代次管理
    async def _bump_epoch(self, rec: TaskRecord, *, reason: str) -> None:
        old_epoch = rec.epoch
        # 无论是否还有在途申请，先释放本代次已确认的资源
        await self._release_current(rec)

        if self.fenced:
            # 栅栏：显式宣告旧代次死亡。取消消息在传输层与迟到申请赛跑，
            # 管理器侧用 canceled 集合保证旧代次的申请再也建立不了预留。
            for resource in RESOURCES:
                req = CancelRequest(rec.task.id, old_epoch, resource)
                task = self.transport.send(req, lambda _r: None)
                self._transport_tasks.add(task)
                task.add_done_callback(self._transport_tasks.discard)
        else:
            # naive：不通知资源进程，只在本地换代次。旧代次在途申请若之后
            # 成功，管理器侧会出现调度器不再认识的预留（孤儿资源）。
            for key, inflight in list(self._inflight.items()):
                if key[0] == rec.task.id and key[1] == old_epoch:
                    self._inflight.pop(key, None)
        # 两种模式下都清掉本任务遗留的在途条目（fenced 模式下迟到回报到达时
        # 管理器会以 epoch-canceled 拒绝；naive 模式则由审计捕获孤儿预留）
        for key in [k for k in self._inflight
                    if k[0] == rec.task.id and k[1] == old_epoch]:
            self._inflight.pop(key, None)

        # 轮转到下一个兼容规格
        rec.spec_index = (rec.spec_index + 1) % len(rec.task.specs)
        rec.epoch = old_epoch + 1
        self.metrics.epoch_bumps.append(
            (rec.task.id, old_epoch, rec.epoch, reason))

    def _record_grant(self, rec: TaskRecord, resource: str,
                      reply: ApplyReply) -> None:
        amount = reply_amount(rec, resource)
        rec.allocations[resource] = Allocation(
            reservation_id=reply.reservation_id,
            resource=resource,
            amount=amount,
            epoch=rec.epoch,
            granted_at=self._clock(),
        )

    def _handle_stale_reply(self, reply: ApplyReply) -> None:
        if not reply.ok:
            # 迟到的拒绝：无资源副作用，忽略即可
            return
        if not self.fenced:
            # 管理器侧已建立预留，naive 调度器却没有任何在途申请能认领它：
            # 资源被一个死亡代次永久持有，直到审计发现。
            self.abandoned.append({
                "task_id": reply.task_id,
                "epoch": reply.epoch,
                "resource": reply.resource,
                "reservation_id": reply.reservation_id,
            })
            self.metrics.stale_success += 1
        # fenced 模式下管理器根本不会为已取消代次建立预留（reason=
        # epoch-canceled, ok=False），走上面的分支被安全忽略。

    def _note_live_failure(self, rec: TaskRecord,
                           replies: dict) -> None:
        reasons = {r: (rep.reason if rep is not None else "timeout")
                   for r, rep in replies.items()}
        self.metrics.attempt_failures.append((rec.task.id, rec.epoch, reasons))

    # ---------------------------------------------------------- 回收
    async def _release_current(self, rec: TaskRecord) -> None:
        for resource, alloc in list(rec.allocations.items()):
            req = ReleaseRequest(
                rec.task.id, alloc.epoch, resource,
                alloc.amount, alloc.reservation_id)
            task = self.transport.send(req, self._on_release_reply)
            self._transport_tasks.add(task)
            task.add_done_callback(self._transport_tasks.discard)
        rec.allocations.clear()

    async def quiesce(self) -> None:
        """等待所有已发出的传输消息送达并处理完，再做审计/汇总。"""
        while self._transport_tasks:
            await asyncio.gather(*list(self._transport_tasks))

    def _on_release_reply(self, reply: Reply) -> None:
        assert isinstance(reply, ReleaseReply)
        if not reply.ok:
            # 身份不匹配 / 预留已不在：记录但不恐慌，说明 cancel 已先回收
            self.metrics.release_mismatches.append(
                (reply.task_id, reply.epoch, reply.resource, reply.reason))

    async def _finish(self, rec: TaskRecord) -> None:
        await self._release_current(rec)
        rec.state = TaskState.DONE
        rec.finished_at = self._clock()
        self.release_tenant_slot(rec.task.id)
        self.metrics.completed += 1

    # ============================================================== 审计
    def audit(self) -> AuditResult:
        """交叉核对两个管理器的真实账本与调度器的认知账本。"""
        free, capacity, ownership = {}, {}, []
        balanced = True
        for resource, mgr in self.managers.items():
            balanced = balanced and mgr.invariant_holds()
            free[resource] = mgr.free
            capacity[resource] = mgr.capacity
            for res in mgr.reservations.values():
                ownership.append({
                    "resource": resource,
                    "reservation_id": res.reservation_id,
                    "task_id": res.task_id,
                    "epoch": res.epoch,
                    "amount": res.amount,
                })

        # 调度器认知的活预留
        expected: dict[str, tuple[str, int, str]] = {}
        for rec in self.records.values():
            for alloc in rec.allocations.values():
                expected[alloc.reservation_id] = (
                    rec.task.id, alloc.epoch, alloc.resource)

        live_epochs = {(tid, rec.epoch)
                       for tid, rec in self.records.items()
                       if rec.state in (TaskState.ALLOCATING,
                                        TaskState.RUNNING)}

        phantom, leaks = [], []
        for rid, (tid, epoch, resource) in expected.items():
            if rid not in self.managers[resource].reservations:
                phantom.append({"task_id": tid, "epoch": epoch,
                                "resource": resource, "reservation_id": rid})

        for item in ownership:
            tid, epoch = item["task_id"], item["epoch"]
            # 管理器持有，但不属于任何活代次：孤儿资源（泄漏）
            if (tid, epoch) not in live_epochs:
                leaks.append(item)
            # 或调度器根本不认识这条预留（naive 模式的死亡代次预留）
            if item["reservation_id"] not in expected and item not in leaks:
                leaks.append(item)

        return AuditResult(
            balanced=balanced, free=free, capacity=capacity,
            ownership=ownership, phantom=phantom, leaks=leaks)


@dataclass
class InFlight:
    req: ApplyRequest
    event: asyncio.Event
    reply: Optional[ApplyReply]
    born_at: float


def reply_amount(rec: TaskRecord, resource: str) -> int:
    return rec.spec.memory if resource == MEMORY else rec.spec.devices


@dataclass
class SchedulerMetrics:
    admitted: int = 0
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    admission_rejects: int = 0
    timeouts: int = 0
    stale_success: int = 0
    alloc_wait: list = field(default_factory=list)
    alloc_latency: list = field(default_factory=list)
    lock_wait: list = field(default_factory=list)
    device_hoard_time: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    spec_switches: list = field(default_factory=list)
    epoch_bumps: list = field(default_factory=list)
    attempt_failures: list = field(default_factory=list)
    release_mismatches: list = field(default_factory=list)

    def percentile(self, values: list, p: float) -> float:
        if not values:
            return 0.0
        s = sorted(values)
        i = min(len(s) - 1, int(round(p * (len(s) - 1))))
        return s[i]

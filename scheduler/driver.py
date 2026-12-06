"""可复现场景驱动：迟到回报复现 + 混合负载下两种策略对比。

设计原则：
- 故障序列（延迟、拒绝、迟到）由带种子的随机数**一次性生成**，两种分配策略
  跑同一份 :class:`FaultPlan`，所以策略对比只受策略本身影响。
- 每个场景结束都做三方对账（调度器认知 vs 设备进程账本 vs 内存进程账本），
  把“剩余资源实际归谁”打印出来并断言不变量。
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

from .manager import ResourceManager
from .models import (
    DEVICES,
    MEMORY,
    RESOURCES,
    AuditResult,
    Spec,
    Task,
    Tenant,
)
from .scheduler import Scheduler, Strategy
from .transport import FaultPlan, ManagerActor, Transport

# 三种兼容规格：设备/内存比例不同，任务可在它们之间切换
SPEC_SMALL = Spec("small", devices=1, memory=3)
SPEC_BALANCED = Spec("balanced", devices=2, memory=6)
SPEC_LARGE = Spec("large", devices=4, memory=10)
SPECS = (SPEC_SMALL, SPEC_BALANCED, SPEC_LARGE)


# ------------------------------------------------------------- 环境装配
def build_world(fault: FaultPlan, strategy: Strategy, *,
                fenced: bool, device_cap: int = 8, mem_cap: int = 48,
                attempt_timeout: float | None = None,
                max_attempts: int = 8):
    loop = asyncio.get_running_loop()
    clock = loop.time
    mgrs = {
        DEVICES: ResourceManager("device-process", DEVICES, device_cap),
        MEMORY: ResourceManager("memory-process", MEMORY, mem_cap),
    }
    transport = Transport(fault, clock)
    for mgr in mgrs.values():
        transport.attach(ManagerActor(mgr, clock))
    sched = Scheduler(
        mgrs, transport, strategy,
        fenced=fenced, attempt_timeout=attempt_timeout, clock=clock)
    return sched, mgrs, transport


# ------------------------------------------------------------- 确定性负载
@dataclass
class Workload:
    tasks: list
    arrivals: dict        # task_id -> 相对到达时刻
    plan: FaultPlan


def make_workload(seed: int, n_tasks: int, *,
                  device_cap: int = 8, mem_cap: int = 48,
                  refuse_p: float = 0.25,
                  late_p: float = 0.18,
                  arrival_spread: float = 1.0,
                  faults: bool = True) -> Workload:
    """生成确定性负载。

    故障决策按 ``(task, 尝试序号, 资源)`` 用独立的派生随机流现场判定，
    而不是按 ``(task, epoch)`` 预生成——因为两种策略“第 n 次尝试对应哪个
    epoch/规格”的路径不同，按 epoch 预生成会让同一任务在不同策略下命中
    不同的故障集合，污染策略对比。按尝试序号决策后，无论策略如何换规格，
    任务第 n 次申请某资源遇到的拒绝/延迟完全一致。
    """
    rng = random.Random(seed)
    tenants = [Tenant(f"tenant-{i}", quota=5) for i in range(4)]

    tasks, arrivals = [], []
    for i in range(n_tasks):
        tenant = tenants[i % len(tenants)]
        specs = (SPECS[rng.randrange(2)], SPECS[rng.randrange(1, 3)])
        if specs[0] == specs[1]:
            specs = (SPEC_SMALL, SPEC_BALANCED)
        task = Task(
            id=f"t{i:03d}", tenant=tenant, specs=specs,
            run_duration=rng.uniform(0.04, 0.12))
        tasks.append(task)
        arrivals.append(rng.uniform(0.0, 0.06 * n_tasks * arrival_spread))

    def decide(task_id: str, epoch: int, resource: str, kind: str) -> bool:
        sub = random.Random(f"{seed}|{task_id}|{epoch}|{resource}|{kind}")
        return sub.random() < (refuse_p if kind == "refuse" else late_p)

    def is_refuse(task_id: str, epoch: int, resource: str) -> bool:
        # 拒绝与迟到互斥：先 roll 拒绝，未拒绝才 roll 迟到
        return decide(task_id, epoch, resource, "refuse")

    def is_late(task_id: str, epoch: int, resource: str) -> bool:
        if decide(task_id, epoch, resource, "refuse"):
            return False
        return decide(task_id, epoch, resource, "late")

    def late_delay(task_id: str, epoch: int, resource: str) -> float:
        sub = random.Random(f"{seed}|{task_id}|{epoch}|{resource}|delay")
        base = 0.02 if resource == DEVICES else 0.015
        return base + sub.uniform(0.08, 0.16)

    plan = FaultPlan(base_delays={DEVICES: 0.02, MEMORY: 0.015})
    if faults:
        plan.decide_refuse = is_refuse
        plan.decide_late = is_late
        plan.late_delay = late_delay
    return Workload(tasks, dict(zip([t.id for t in tasks], arrivals)), plan)


# ------------------------------------------------------------- 利用率采样
class CapacitySampler:
    """按固定节拍采样两种资源的占用，时间加权求平均利用率。"""

    def __init__(self, managers, interval: float = 0.005):
        self.managers = managers
        self.interval = interval
        self.samples: dict[str, list[int]] = {r: [] for r in RESOURCES}
        self._task = None

    async def _run(self):
        while True:
            await asyncio.sleep(self.interval)
            for r, mgr in self.managers.items():
                used = mgr.capacity - mgr.free
                self.samples[r].append(used)

    async def __aenter__(self):
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc):
        self._task.cancel()

    def utilization(self) -> dict[str, float]:
        out = {}
        for r, vals in self.samples.items():
            cap = self.managers[r].capacity
            out[r] = (sum(vals) / len(vals) / cap) if vals else 0.0
        return out


# ============================================================= 场景一：迟到回报
async def run_stale_scenario(*, fenced: bool, apply_gate: bool = True):
    """同一任务连续换规格，其中一次申请的成功回报严重迟到。

    时序设计（门控在任务启动前注册，保证可复现）：

    1. 任务以 e0 申请设备+内存，e0 的内存回报被门控卡住；
    2. 外部要求换规格 e0 -> e1（fenced 模式同时向两个进程发 epoch 取消）；
    3. e1 的设备申请在进入管理器前被门控，外部再换规格 e1 -> e2，
       放行后“取消先于申请到达”（apply gate 复现）；
    4. 最后放行 e0 那条迟到的内存成功回报，看它到底能不能建立预留。

    fenced=True  -> 旧代次已死亡，管理器以 epoch-canceled 拒绝，账目干净。
    fenced=False -> naive 模式，迟到成功真的建了预留，形成孤儿资源泄漏。
    """
    task_id = "job-X"
    plan = FaultPlan(base_delays={DEVICES: 0.01, MEMORY: 0.01})
    plan.reply_gates[(task_id, 0, MEMORY)] = asyncio.Event()
    if apply_gate:
        plan.apply_gates[(task_id, 1, DEVICES)] = asyncio.Event()

    sched, mgrs, _ = build_world(plan, Strategy.DEVICE_FIRST,
                                 fenced=fenced, attempt_timeout=None)

    task = Task(task_id, Tenant("t1", quota=3),
                (SPEC_SMALL, SPEC_BALANCED, SPEC_LARGE), run_duration=0.05)
    runner = asyncio.create_task(sched.run_task(task))

    # 等 e0 申请发出、回报被门控
    await asyncio.sleep(0.02)
    await sched.request_switch_spec(task_id)          # e0 -> e1
    await asyncio.sleep(0.01)
    if apply_gate:
        await sched.request_switch_spec(task_id)      # e1 -> e2
        await asyncio.sleep(0.01)
        plan.apply_gates[(task_id, 1, DEVICES)].set()  # 取消已先到
    await asyncio.sleep(0.02)
    plan.reply_gates[(task_id, 0, MEMORY)].set()       # 迟到的 e0 成功回报
    result = await runner
    await sched.quiesce()

    audit = sched.audit()
    return sched, mgrs, audit, result


# ============================================================= 场景二：混合负载对比
async def run_mixed_load(seed: int, n_tasks: int, strategy: Strategy,
                         *, arrival_spread: float = 1.0,
                         faults: bool = True):
    workload = make_workload(seed, n_tasks,
                             arrival_spread=arrival_spread, faults=faults)
    sched, mgrs, _ = build_world(workload.plan, strategy, fenced=True)

    async with CapacitySampler(mgrs) as sampler:
        runners = []
        for task in workload.tasks:
            await asyncio.sleep(
                workload.arrivals[task.id] / max(1, n_tasks) / 4)
            runners.append(asyncio.create_task(sched.run_task(task)))
        await asyncio.gather(*runners)
        await sched.quiesce()

    return sched, mgrs, sched.audit(), sampler.utilization()


def summarize(sched: Scheduler, audit: AuditResult, label: str) -> dict:
    m = sched.metrics
    p95 = lambda xs: m.percentile(xs, 0.95)
    avg = lambda xs: sum(xs) / len(xs) if xs else 0.0
    capacity_rejects = sum(
        1 for _t, _e, reasons in m.attempt_failures
        for why in reasons.values() if why == "capacity")
    remote_rejects = sum(
        1 for _t, _e, reasons in m.attempt_failures
        for why in reasons.values() if why == "remote-refused")
    return {
        "label": label,
        "admitted": m.admitted,
        "completed": m.completed,
        "failed": m.failed,
        "admission_rejects": m.admission_rejects,
        "capacity_rejects": capacity_rejects,
        "remote_rejects": remote_rejects,
        "timeouts": m.timeouts,
        "avg_alloc_wait": round(avg(m.alloc_wait), 4),
        "p95_alloc_wait": round(p95(m.alloc_wait), 4),
        "avg_lock_wait": round(avg(m.lock_wait), 4),
        "max_lock_wait": round(max(m.lock_wait, default=0.0), 4),
        "device_hoard": round(sum(m.device_hoard_time), 4),
        "avg_attempts": round(avg(m.attempts), 2),
        "spec_switches": sum(m.spec_switches),
        "stale_success_seen": m.stale_success,
        "leaks": len(audit.leaks),
        "phantom": len(audit.phantom),
        "balanced": audit.balanced,
    }

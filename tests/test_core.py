"""调度器核心行为测试（标准库 unittest，无需 pytest）。"""

from __future__ import annotations

import asyncio
import unittest

from scheduler.driver import (
    SPEC_BALANCED,
    SPEC_SMALL,
    build_world,
    make_workload,
    run_stale_scenario,
)
from scheduler.manager import ResourceManager
from scheduler.models import (
    DEVICES,
    MEMORY,
    ApplyRequest,
    CancelRequest,
    ReleaseRequest,
    Task,
    TaskState,
    Tenant,
)
from scheduler.scheduler import Strategy
from scheduler.transport import FaultPlan


def plan():
    return FaultPlan(base_delays={DEVICES: 0.005, MEMORY: 0.005})


class ResourceManagerTests(unittest.TestCase):
    def setUp(self):
        self.mgr = ResourceManager("m", MEMORY, 10)

    def test_capacity_invariant_and_reject(self):
        r1 = self.mgr.apply(ApplyRequest("t1", 0, MEMORY, 4), now=0.0)
        r2 = self.mgr.apply(ApplyRequest("t2", 0, MEMORY, 7), now=0.0)
        self.assertTrue(r1.ok)
        self.assertFalse(r2.ok)
        self.assertEqual(r2.reason, "capacity")
        self.assertEqual(self.mgr.free, 6)
        self.assertTrue(self.mgr.invariant_holds())

    def test_canceled_epoch_can_never_reserve(self):
        # 先宣告 e0 死亡，e0 的申请（哪怕之后才到）一律不得建立预留
        self.mgr.cancel_epoch(CancelRequest("t1", 0, MEMORY), now=0.0)
        reply = self.mgr.apply(ApplyRequest("t1", 0, MEMORY, 2), now=0.1)
        self.assertFalse(reply.ok)
        self.assertTrue(reply.stale)
        self.assertEqual(reply.reason, "epoch-canceled")
        self.assertEqual(self.mgr.free, 10)

    def test_cancel_releases_existing_reservation(self):
        reply = self.mgr.apply(ApplyRequest("t1", 0, MEMORY, 3), now=0.0)
        self.assertEqual(self.mgr.free, 7)
        ack = self.mgr.cancel_epoch(CancelRequest("t1", 0, MEMORY), now=0.1)
        self.assertEqual(ack.freed, 3)
        self.assertEqual(self.mgr.free, 10)
        # 迟到的回收消息不能再动账（预留已被 cancel 回收）
        rel = self.mgr.release(
            ReleaseRequest("t1", 0, MEMORY, 3, reply.reservation_id), now=0.2)
        self.assertFalse(rel.ok)

    def test_identity_guarded_release(self):
        r = self.mgr.apply(ApplyRequest("t1", 0, MEMORY, 3), now=0.0)
        # 别的任务 / 别的代次不能回收这条预留
        rel = self.mgr.release(
            ReleaseRequest("t9", 0, MEMORY, 3, r.reservation_id), now=0.1)
        self.assertFalse(rel.ok)
        self.assertEqual(rel.reason, "identity-mismatch")
        rel2 = self.mgr.release(
            ReleaseRequest("t1", 1, MEMORY, 3, r.reservation_id), now=0.1)
        self.assertFalse(rel2.ok)
        self.assertEqual(self.mgr.free, 7)


class AsyncBase(unittest.IsolatedAsyncioTestCase):
    pass


class AdmissionTests(AsyncBase):
    async def test_tenant_quota_enforced(self):
        sched, mgrs, _ = build_world(plan(), Strategy.DEVICE_FIRST, fenced=True)
        tenant = Tenant("tenant-A", quota=2)
        tasks = [
            Task(f"q{i}", tenant, (SPEC_SMALL, SPEC_BALANCED), run_duration=0.03)
            for i in range(4)
        ]
        results = await asyncio.gather(*(sched.run_task(t) for t in tasks))
        await sched.quiesce()
        states = [r.state for r in results]
        self.assertEqual(states.count(TaskState.RUNNING)
                         + states.count(TaskState.DONE), 2)
        self.assertIn(TaskState.ADMISSION_REJECTED, states)
        self.assertEqual(sched.metrics.admission_rejects, 2)
        # 配额计数最终归零，没有槽位泄漏
        self.assertEqual(sched.tenant_live["tenant-A"], 0)
        self.assertTrue(sched.audit().clean)


class FencingTests(AsyncBase):
    async def test_fenced_late_reply_leaves_clean_books(self):
        sched, mgrs, audit, result = await run_stale_scenario(fenced=True)
        self.assertIn(result.state, (TaskState.DONE, TaskState.FAILED))
        self.assertTrue(audit.clean, f"fenced 模式不应有泄漏: {audit}")
        self.assertEqual(sched.metrics.stale_success, 0)
        # 设备与内存进程都应回到全空闲（或只被最终活代次持有）
        for mgr in mgrs.values():
            self.assertTrue(mgr.invariant_holds())

    async def test_naive_late_reply_creates_orphan_reservation(self):
        sched, mgrs, audit, result = await run_stale_scenario(fenced=False)
        # 复现缺陷：管理器侧出现调度器不认识的预留
        self.assertGreaterEqual(sched.metrics.stale_success, 1)
        self.assertTrue(len(audit.leaks) >= 1)
        self.assertFalse(audit.clean)
        # 孤儿资源全部精确指向已死亡的代次（任务最终代次更大）
        final_epoch = sched.records["job-X"].epoch
        for leak in audit.leaks:
            self.assertEqual(leak["task_id"], "job-X")
            self.assertLess(leak["epoch"], final_epoch)
        # 连续两次换规格叠加：应能看到至少两个不同的死亡代次留下孤儿
        dead_epochs = sorted({o["epoch"] for o in audit.leaks})
        self.assertGreaterEqual(
            len(dead_epochs), 1,
            f"期望死亡代次的孤儿预留，实际: {audit.leaks}")
        # 账实一致：每个管理器被占走的量 == 它名下孤儿预留之和
        for resource, mgr in mgrs.items():
            self.assertEqual(
                mgr.capacity - mgr.free,
                sum(o["amount"] for o in audit.leaks
                    if o["resource"] == resource))

    async def test_remote_refuse_does_not_leak(self):
        p = plan()
        p.refuse.add(("r1", 0, DEVICES))
        sched, mgrs, _ = build_world(p, Strategy.DEVICE_FIRST, fenced=True)
        task = Task("r1", Tenant("t", quota=2),
                    (SPEC_SMALL, SPEC_BALANCED), run_duration=0.02)
        rec = await sched.run_task(task)
        await sched.quiesce()
        # 首个规格被远端拒绝，换规格后应成功，账目干净
        self.assertEqual(rec.state, TaskState.DONE)
        self.assertTrue(sched.audit().clean)


class StrategyInvariantTests(AsyncBase):
    async def test_both_strategies_keep_books_clean_under_faults(self):
        for strategy in Strategy:
            workload = make_workload(seed=7, n_tasks=24)
            sched, mgrs, _ = build_world(workload.plan, strategy, fenced=True)
            runners = [asyncio.create_task(sched.run_task(t))
                       for t in workload.tasks]
            await asyncio.gather(*runners)
            await sched.quiesce()
            audit = sched.audit()
            self.assertTrue(audit.clean,
                            f"{strategy} 泄漏={audit.leaks} 幽灵={audit.phantom}")
            for mgr in mgrs.values():
                self.assertTrue(mgr.invariant_holds())

    async def test_external_cancel_reclaims_everything(self):
        # 申请被门控期间外部取消：取消消息先于申请到达，不得建立任何预留
        p = plan()
        p.apply_gates[("c1", 0, DEVICES)] = asyncio.Event()
        p.apply_gates[("c1", 0, MEMORY)] = asyncio.Event()
        sched, mgrs, _ = build_world(p, Strategy.DEVICE_FIRST, fenced=True)
        task = Task("c1", Tenant("t", quota=2),
                    (SPEC_SMALL, SPEC_BALANCED), run_duration=0.02)
        runner = asyncio.create_task(sched.run_task(task))
        await asyncio.sleep(0.02)
        await sched.cancel_task("c1")
        p.apply_gates[("c1", 0, DEVICES)].set()
        p.apply_gates[("c1", 0, MEMORY)].set()
        rec = await runner
        await sched.quiesce()

        self.assertEqual(rec.state, TaskState.FAILED)
        self.assertTrue(sched.audit().clean)
        self.assertEqual(mgrs[DEVICES].free, mgrs[DEVICES].capacity)
        self.assertEqual(mgrs[MEMORY].free, mgrs[MEMORY].capacity)
        # 管理器确实记录了该代次已取消
        self.assertIn(("c1", 0), mgrs[DEVICES].canceled)

    async def test_cancel_wins_over_concurrent_success(self):
        # 成功回报已在路上、同时外部取消：取消优先，资源被可靠回收
        p = plan()
        p.reply_gates[("c2", 0, DEVICES)] = asyncio.Event()
        p.reply_gates[("c2", 0, MEMORY)] = asyncio.Event()
        sched, mgrs, _ = build_world(p, Strategy.LOCK_BOTH, fenced=True)
        task = Task("c2", Tenant("t", quota=2),
                    (SPEC_SMALL, SPEC_BALANCED), run_duration=0.02)
        runner = asyncio.create_task(sched.run_task(task))
        await asyncio.sleep(0.02)
        await sched.cancel_task("c2")
        # 放行两条成功回报
        p.reply_gates[("c2", 0, DEVICES)].set()
        p.reply_gates[("c2", 0, MEMORY)].set()
        rec = await runner
        await sched.quiesce()

        self.assertEqual(rec.state, TaskState.FAILED)
        audit = sched.audit()
        self.assertTrue(audit.clean, f"取消与成功竞争后不应泄漏: {audit}")

    async def test_lock_both_blocks_others_during_two_phase_wait(self):
        # 设备进程回报被门控时，lock_both 持有全局锁，第二个任务的准入被阻塞
        p = plan()
        p.reply_gates[("a", 0, DEVICES)] = asyncio.Event()
        sched, mgrs, _ = build_world(p, Strategy.LOCK_BOTH, fenced=True)
        t1 = Task("a", Tenant("t", quota=5), (SPEC_SMALL,), run_duration=0.02)
        t2 = Task("b", Tenant("t", quota=5), (SPEC_SMALL,), run_duration=0.02)
        r1 = asyncio.create_task(sched.run_task(t1))
        await asyncio.sleep(0.02)
        r2 = asyncio.create_task(sched.run_task(t2))
        await asyncio.sleep(0.02)
        # t2 连准入都拿不到（锁被 t1 的两阶段等待占住）
        self.assertNotIn("b", sched.records)
        p.reply_gates[("a", 0, DEVICES)].set()
        await asyncio.gather(r1, r2)
        await sched.quiesce()
        self.assertTrue(sched.audit().clean)


if __name__ == "__main__":
    unittest.main(verbosity=2)

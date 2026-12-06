"""命令行入口。

用法：
    python -m scheduler demo-stale          # 复现迟到回报（fenced vs naive 对照）
    python -m scheduler compare             # 混合负载下两种策略对比
    python -m scheduler all                 # 两者都跑
"""

from __future__ import annotations

import argparse
import asyncio
import json

from .driver import (
    run_mixed_load,
    run_stale_scenario,
    summarize,
)
from .scheduler import Strategy


def _print_ownership(title, audit):
    print(f"\n--- {title} ---")
    print(f"容量守恒: {audit.balanced}；空闲: {audit.free}；"
          f"幽灵预留: {len(audit.phantom)}；孤儿预留: {len(audit.leaks)}")
    if audit.ownership:
        print("管理器侧资源实际归属：")
        for o in audit.ownership:
            print(f"  {o['resource']:7s} {o['amount']:>2} 单位 -> "
                  f"task={o['task_id']} epoch=e{o['epoch']} "
                  f"[{o['reservation_id']}]")
    else:
        print("管理器侧无任何预留（资源全部空闲）。")
    if audit.leaks:
        print("!! 孤儿资源（属于死亡代次，无人可回收）：")
        for o in audit.leaks:
            print(f"  {o}")


async def demo_stale():
    print("=" * 68)
    print("场景一：同一任务连续换规格 + 一次迟到的成功回报")
    print("=" * 68)

    for fenced in (True, False):
        mode = "fenced（代次栅栏，生产正确实现）" if fenced else "naive（无栅栏，对照缺陷）"
        print(f"\n########## 模式：{mode} ##########")
        sched, mgrs, audit, result = await run_stale_scenario(fenced=fenced)
        rec = sched.records["job-X"]
        print(f"最终状态: {rec.state.value}，最终代次: e{rec.epoch}，"
              f"换规格次数: {rec.spec_switches}")
        print(f"调度器观察到的迟到成功: {sched.metrics.stale_success} 次，"
              f"abandoned 记录: {len(sched.abandoned)} 条")
        _print_ownership(f"{mode} - 三方对账", audit)

    print("\n结论：fenced 模式下迟到回报命中已死亡代次，管理器拒绝建立预留，")
    print("资源完整归还；naive 模式下迟到成功建立了无人认领的预留，内存被")
    print("死亡代次永久占用——这就是“剩余资源实际归谁”的答案。")


async def compare(seeds=(11, 23, 37), n_tasks=60):
    print("=" * 78)
    print("场景二：混合负载下 lock_both 与 device_first 的阻塞对比")
    print("  同一组种子生成完全相同的故障序列；两策略唯一区别是临界区设计")
    print("=" * 78)
    load_levels = [("轻载(到达分散)", 1.0), ("高负载(到达密集)", 0.25)]
    rows = []
    # 每个负载档先跑零故障基线（隔离纯调度效应），再跑混合故障
    for load_name, spread in load_levels:
        for faults in (False, True):
            tag = "零故障" if not faults else "混合故障"
            for seed in seeds:
                for strategy in Strategy:
                    sched, mgrs, audit, utilization = await run_mixed_load(
                        seed, n_tasks, strategy,
                        arrival_spread=spread, faults=faults)
                    label = f"{load_name} {tag} s{seed} {strategy.value}"
                    row = summarize(sched, audit, label)
                    row["util_dev"] = round(utilization["devices"], 3)
                    row["util_mem"] = round(utilization["memory"], 3)
                    assert audit.clean, (
                        f"fenced 模式出现泄漏: {audit.leaks}/幽灵:{audit.phantom}")
                    rows.append(row)

    headers = ["label", "completed", "failed", "admission_rejects",
               "capacity_rejects", "remote_rejects",
               "avg_alloc_wait", "p95_alloc_wait", "avg_lock_wait",
               "max_lock_wait", "device_hoard", "avg_attempts",
               "util_dev", "util_mem", "leaks"]
    widths = {h: max(len(h), max(len(str(r[h])) for r in rows)) for h in headers}
    print()
    print("  ".join(h.ljust(widths[h]) for h in headers))
    print("-" * (sum(widths.values()) + 2 * len(headers)))
    for r in rows:
        print("  ".join(str(r[h]).ljust(widths[h]) for h in headers))

    print("\n按 负载档 × 故障 × 策略 聚合（3 个种子均值）：")
    for load_name, _ in load_levels:
        for tag in ("零故障", "混合故障"):
            for strategy in Strategy:
                sub = [r for r in rows
                       if load_name in r["label"] and tag in r["label"]
                       and strategy.value in r["label"]]
                agg = {h: round(sum(r[h] for r in sub) / len(sub), 4)
                       for h in headers if isinstance(sub[0][h], (int, float))}
                print(f"  {load_name:14s} {tag:6s} {strategy.value:12s} "
                      f"{json.dumps(agg, ensure_ascii=False)}")
    print("\n解读：")
    print(" 1) 零故障基线下即可看到 lock_both 的 max_lock_wait（队头阻塞），")
    print("    device_first 的 lock_wait≈0、alloc_wait 更低；")
    print(" 2) device_first 的失败几乎全是 capacity_rejects——它先占稀缺设备、")
    print("    内存没谈成时设备短暂空转，争用下放大了设备容量压力；")
    print(" 3) 两种策略在 fenced 模式下 leaks 恒为 0，账目始终守恒。")
    return rows


async def amain(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scheduler")
    parser.add_argument("cmd", choices=["demo-stale", "compare", "all"],
                        nargs="?", default="all")
    args = parser.parse_args(argv)
    if args.cmd in ("demo-stale", "all"):
        await demo_stale()
    if args.cmd in ("compare", "all"):
        await compare()


def main():
    asyncio.run(amain())


if __name__ == "__main__":
    main()

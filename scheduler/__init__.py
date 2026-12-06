"""多租户容器调度器仿真包。

模块划分：

- ``models``    任务身份、规格、消息、预留等数据结构
- ``manager``   纯逻辑的资源管理器（设备进程 / 内存进程各持有一个实例）
- ``transport`` 进程边界与消息投递（延迟、拒绝、迟到回报、栅栏事件）
- ``scheduler`` 准入 / 分配 / 回收共用任务身份的调度器，含两种分配策略与 epoch 栅栏
- ``driver``    可复现场景脚本：迟到回报复现、混合负载对比实验
"""

from .models import Spec, Task, Tenant
from .scheduler import Scheduler

__all__ = ["Spec", "Task", "Tenant", "Scheduler"]

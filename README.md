# ToolMemorySim2Real

把工具使用经验从 Sim RAX 迁移到 Real RAX。输入是成功与失败记录、候选经验和成对仿真结果，输出是带适用条件的建议、预期局部效果和失败检查项。真机自行确定抓取位姿、位置、运动幅度和力度。

**当前范围**　这是独立的 Python 参考实现。包含可运行的合成示例、离线 Agent 接口和仿真回调协议。没有内置 RAX、物理引擎、视觉识别器或机械臂驱动，也不会直接执行动作。Real → Sim 建模不在本模块内。

## 一分钟跑通

在仓库根目录用 Python 3.10+ 执行，无第三方运行依赖。

```bash
python -m toolmemory.demo --out runs/hook
python -m unittest discover -s tests -v
```

输出目录必须是新目录。可选安装方式为 `python -m pip install .`，之后也可用 `toolmemory --help`。示例默认从仓库的 [examples/hook.json](examples/hook.json) 读取两条候选规则。

钩拉托盘示例用一个简化几何模型和脚本策略生成 100 条历史记录。历史策略同时偏好后部抓取和先钩住托盘边缘，二者的观测成功率差都很大。再用三种间隙、每种 40 个新种子做成对实验。这个模型特意让抓取位置与结果没有因果关系，用来检测错误迁移。

| 候选经验 | 观测成功率差 | 物理干预评分 | 建议消融评分 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 先钩住托盘边缘再拉 | 0.920 | 0.906 | 0.539 | candidate |
| 从手柄后部抓取 | 0.902 | 0.000 | 0.000 | rejected |

这些是固定种子的**合成回归样例**。示例策略按文本识别建议，数字不代表真实 RAX 或机器人的收益。

| 文件 | 用途 |
| --- | --- |
| `episodes.jsonl`、`draft.json` | 原始结构化记录、规则的正反例 ID 和筛选结果 |
| `trials.jsonl`、`verified.json` | 每组四次仿真结果、分环境统计和迁移状态 |
| `context.json`、`packet.json`、`rax.txt` | 当前场景、可供程序读取的建议和可注入 Agent 的文本 |
| `mock_feedback.jsonl`、`updated.json` | 模拟真机反馈及更新后的记忆 |

## 1. 从探索记录产生候选知识

所有数据按 `task + tool_family + sim_version` 隔离。一个文件对应一个范围。建议按设计、抓取、交互、失败恢复分类，分别用 `design / grasp / interaction / failure` 表示。每条知识描述一个可测试的正向行为。负面经验可转为“发生某种失败时应尝试什么”。

**已有结构化记录**时，把仿真器或人工标注得到的布尔事实写成 JSONL。缺失或不确定观测用 null。以下为单条示意，实际筛选需要多条正反例。

```json
{"id":"sim-a","task":"pull_tray","tool_family":"hook","sim_version":"tray-v1","success":true,"facts":{"lip_accessible":true,"hook_behind_lip":true,"held_at_rear":false,"tray_follows":true}}
```

每条候选规则在 [hook.json](examples/hook.json) 中定义。将 `when` 限定为动作前可观察的条件。`behavior` 表示是否实际做到了建议的行为，`effect` 表示后续可观测的局部响应。二者都要独立于最终任务标签。`depends_on` 记录相关仿真部件。

```bash
python -m toolmemory extract examples/hook.json runs/hook/episodes.jsonl -o runs/draft.json
```

**只有 RAX 文字笔记**时，每行包含相同的范围、id、success 和 notes 字符串。将 request 输出作为外部 RAX 或模型的工作项，再把返回的规则和标注交给 propose。命令本身不调用在线模型。

```bash
python -m toolmemory request notes.jsonl -o request.json
python -m toolmemory propose notes.jsonl response.json -o draft.json
```

[proposal.py](toolmemory/proposal.py) 给出响应结构并逐条匹配原始 ID。模型不能通过标注改写任务成败。先检查标注质量和文本，尤其是参数、命令及不可信日志内容。程序只做字段白名单和基础数字检查，无法判定所有自然语言建议的可靠性。

两条路径都按适用条件分组。默认行为成立和不成立各需至少 2 条记录，两组任务成功率差至少 0.1。未知行为不计。只通过初筛的经验处于 screened 状态，不能导出。历史数据里从未变化过的行为需要补充对照，不能据此认定无用。

## 2. 在仿真中分别测试行为和建议

使用 [run_pairs](toolmemory/verification.py) 接入真实的仿真和 Agent。每个 case 包含上述范围、environment、seed、budget、初始 facts，以及可选的场景快照路径、工具版本等。选择独立于提取集的新场景。只在仿真端运行此接口。

```python
from toolmemory import run_pairs, verify, packet, render_prompt

# draft 来自 extract。cases 是独立测试场景。rollout 由你的仿真适配器实现。
trials = list(run_pairs(draft, cases, rollout))
verified = verify(draft, trials)
bundle = packet(verified, context, changed_parts=[], limit=3)
text_for_real_rax = render_prompt(bundle)
```

回调签名为 `rollout(case, *, intervention, advice) -> dict`。在每次调用前重置仿真、随机数、Agent 记忆和预算。保存所有行以便复查，不能把一个实验分支的记忆带到另一个分支。

| 模式 | 分支 | 仿真端应执行的操作 |
| --- | --- | --- |
| physical | intervention 为 (行为名, False/True)，advice 为空 | 从同一快照构造未满足或满足条件的可行操作。其他条件尽量保持一致，必要时重新求解可达轨迹。 |
| advice | intervention 为空，advice 为空或定性建议字典 | 同一个 Sim RAX 分别不看或看到这条建议，两次都自由探索。 |

回调需返回布尔字段 `success` 和 `feasible`。可实施的 physical 分支还需根据实际观测返回 `established`。若运动不可达、状态无法确认或干预未实现，标为不可实施，整组四次排除并记录数量。注意这会使两种评分都针对可比较的子集，应额外检查排除比例。重复分支、缺失分支、不同初态或预算、旧版本规则会被拒绝。参考 [demo.rollout](toolmemory/demo.py)。

每种模式独立计算同一种子下的成败差（开启减去关闭），先按环境求平均，再对各环境等权计算 `score = mean - penalty × std`。默认至少两个环境，每个至少三个完整组。两个评分均需达到 0.05，且任何环境的平均收益不能为负。penalty 默认 0.5。这些是可调的启发式阈值，不能代替独立真机实验或统计显著性检验。

```bash
python -m toolmemory verify runs/draft.json runs/hook/trials.jsonl -o runs/verified.json
python -m toolmemory export runs/verified.json runs/hook/context.json -o runs/packet.json
python -m toolmemory export runs/verified.json runs/hook/context.json --prompt
```

## 3. Real RAX 使用和反馈

只将导出的提示交给真机 Agent。保留 packet 中的规则 ID、revision 和观测字段用于回传。候选经验按建议评分排序，前提未知则跳过。可用 `--changed-part tray_lip` 临时屏蔽依赖该部件的经验。仿真版本变更时需要重新提取和验证。

每条反馈包含范围、episode_id、rule_id、revision 和 facts。事实字段与仿真共用命名，分别记录前提、行为是否成立和效果是否出现。按规则与真机尝试 ID 去重。示例可查看运行后生成的 mock_feedback.jsonl。

```bash
python -m toolmemory feedback runs/verified.json runs/hook/mock_feedback.jsonl -o runs/updated.json
python -m toolmemory export runs/updated.json runs/hook/context.json --prompt
```

- 前提不符、行为未建立或效果未知时只记日志。未钩住时托盘没动，不足以否定建议。
- 成立且产生预期局部效果时保留（retained）。一次明确反例就转入 review 并停止正常导出。复核试验可继续回传，默认同一修订累计两次反例后停用（disabled）。有冲突的记录留待复核。
- 改写规则时保持 ID，修改条件或建议，重新 extract 和 verify。用 `python -m toolmemory revise old.json fresh_verified.json engage -o revised.json` 安装新版本。旧版本存入 archive，历史反馈仍可追溯。不得直接用旧实验激活改写后的建议。

## 4. 真机验证建议

先固定工具、初态分布和单次预算，配对比较无记忆、原始仿真记忆、仅抽象、抽象加双重验证四种条件。分别报告预算内成功率、首次成功尝试数（保留未成功试验）、重复失败、被排除样本和总耗时。示例程序只验证数据流和筛选逻辑。

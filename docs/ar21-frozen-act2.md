# AR21 冻结权重分幕复测

AR20 的同批 512 局里，G2、Old、Fresh 分别赢 284、291、262 局。Fresh 相对 Old 的胜率差为 −5.66 个百分点，进入第二幕少 19 局。AR21 用相同种子和权重核对，在共同的 G2 开局下，第二幕切换到 Fresh 有没有收益。

| 组别 | 第一幕 | 第二幕 | 第三幕 |
|---|---|---|---|
| G2 | G2 | G2 | G2 |
| Old_act2 | G2 | Old | G2 |
| Fresh_act2 | G2 | Fresh | G2 |

引擎、合法动作掩码、贪心推理规则及四局一批的独立进程配置沿用 AR20。候选检查点只在第二幕多选局面出分，原 G2 推理仍保留完整批次。每局验证 G2 终局与 AR20 档案一致，并核对接管组从开局到首次改变动作的观测和 G2 拟选动作。失配或异常终局在对应比较里计入未知。

主比较为 `Fresh_act2_minus_Old_act2.wins`。同时报告相对 G2 的整局胜率和进第三幕率，并给出同一批 G2 第二幕入口局中的配对结果。各分幕组与其 AR20 整局版的比较反映切换第一、三幕策略后的总体变化，两幕的贡献仍需单独对照。种子已用于 AR20，本次属于诊断。

从项目根目录运行：

```powershell
& .\scripts\start-entity-ar21.ps1 -Mode Launch -MaxHours 6 -Password
& .\scripts\start-entity-ar21.ps1 -Mode Status -Password
```

`AR21 READY` 表示基线复现、共同前缀与第二幕候选调用通过首批检查。到达预算后可用相同 Launch 命令续跑。服务器输出位于 `data/runs/ppo-picker-6h-20261129/entity-act2-frozen-ar21-v1/run/`。

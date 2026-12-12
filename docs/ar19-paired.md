# AR19 第二幕配对诊断

固定 AR18E 前 512 个种子，保持四个环境、每批每槽全新进程、资格验证过的隔离引擎以及同一 G2 权重。第一幕和第三幕均由 G2 操作。只在第二幕多选决策时调用教师，使用当前公开观测和贪心动作。不修改模型、不采集训练标签。AR18E 已用于模型比较，本轮用于诊断。训练结论需要在新种子上验证。

| 组别 | 战斗中 | 战斗外 |
|---|---|---|
| G2 | G2 | G2 |
| teacher_combat | 教师 | G2 |
| teacher_strategy | G2 | 教师 |
| teacher_both | 教师 | 教师 |

按引擎的 in_combat 分类。战斗外包含路线、奖励、事件、商店等选择。本轮无法再分解到具体策略。教师过往资格审查只覆盖抽样局面，本轮不重新做隐藏信息扰动测试。

## 启动

将包中的 scripts、tests 和 docs 解压到项目根目录。只启动一个版本。旧版已在运行时不要同时启动新版。

```powershell
& .\scripts\start-entity-ar19-paired.ps1 -Mode Launch -MaxHours 6 -Password
& .\scripts\start-entity-ar19-paired.ps1 -Mode Status -Password
```

初次启动先跑四组，核对 G2 终局与 AR18 一致、开局战斗计数为零、第一幕和第二幕入口匹配、各组教师窗口均有调用。新尝试验证后才报 AR19 READY。后台使用独立会话和文件锁，SSH 断开后先查 Status，若 Launch 在收到回执前断开，请勿假定启动成功。约四分钟仍处于 pending 时用 Status 查看。READY 只说明已通过首批检查。

主阶段优先完成三个组，先存 core.json。再补足 teacher_both 的其余种子。6 小时是单次运行预算，按批检查，最后一批可能略超时。若 paused，用同一条 Launch 继续。completed 结果为 summary.json。partial.json 是分阶段中间报告，不能拿不同组数或种子数的进度直接比较。失败信息见 Status。项目服务器相对目录为 data/runs/ppo-picker-6h-20261129/entity-act2-teacher-ar19-paired-v3/run/。各批次写入 batches，缓存验证计划与内容摘要，旧版数据保持独立。

## 读结果

- 主比较沿用 teacher_combat_minus_G2 的 act3，整局 wins 是决策所需的次指标。实验组之间的直接比较和联合组属于探索性分析。多个检验的 p 值未做多重校正。
- raw_evaluation 为原始完成局数据。判断实验效果看 comparisons 和 coverage。优先检查 control_archive_exact、unknown_pairs 和 excluded。配对前逐步核对公开观测及 G2 拟选动作，直到并包含首次教师改动作的决策点。没有改动作时检查全程。失配或未知局只在受影响比较中计入未知。大面积失配应先排查环境。
- delta_pp 为有效配对上左组减右组的百分点差。approx_95ci_pp 为按种子差值计算的正态近似区间，样本不足或差值恒定时留空。planned_delta_bounds_pp 只表示未知结果最坏和最好情形，不是置信区间。entry_cohort_delta_pp 仅计算该比较中已验证且进入第二幕的局。
- 联合效应按同一种子的「整幕接管 − 战斗接管 − 非战斗接管 + G2」计算，再对四组都有效的种子求均值。正值表示两类接管在该指标上的联合提升超过单独提升之和。置信区间跨零时不确认有协同。联合组排名第一仍可能只是相加。
- 如果某一类接管提高进第三幕比例，整局通关却没有改善，优先分析进第三幕时的资源、牌组和策略衔接。只有直接比较和整局指标都支持时才优先投入对应方向。教师接管收益不保证学生训练能获得等量提升。

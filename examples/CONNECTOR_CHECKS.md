# 连接器对照

这里分开检查两个问题。更新连接器是否改变预测，以及更新连接器后人类监督是否优于正确标签监督。已有8次完整训练覆盖四模型、两种监督，固定low-pass、seed0、三轮和5571次更新。视觉塔冻结。数据、来源选模、温度、四指标和2000次配对抽样沿用原方案。

## 比较更新连接器与固定连接器

在包根目录安装后运行下面的命令。它同时报告更新连接器的人类组相对固定连接器人类组，以及相对更新连接器正确标签组的差值。

```sh
python -m hudec --bundle bundle baseline \
  --case connector-checks/external/low-pass/source_nonoverlap/connector_3-qwen-human-low-pass-s0 \
  --case training-checks/external/low-pass/source_nonoverlap/frozen_3-qwen-human-low-pass-s0 \
  --case connector-checks/external/low-pass/source_nonoverlap/connector_3-qwen-correct-low-pass-s0 \
  --output results/connector-qwen-external.json

```

每个差值都是第一组减后面的组。NLL越低越好，其余三项越高越好。报告包含完整配对区间，不只比较两个单独区间是否重叠。

## 查看其他模型与测试视图

bundle/connector_checks_manifest.json列出8组训练，以及每组在三个视图上的新案例和对应固定连接器案例。Qwen与Intern的固定组位于training-checks，LFM与d1复用common-selection案例。固定组不是重新训练得到的新结果。

保留原测试、外部全量和外部去重三个视图。全部四指标、每一项对比的2000次配对区间、不可定义次数与完整CSV保存在bundle/references/connector_checks_20261116。原1482个案例全部保留，新加入24个至1506个，协议仍为12个。24个评分案例不等于24次新训练，也不代表三个独立的外部实验。

## 当前结果的范围

这些结果只覆盖low-pass、seed0和这套三轮训练设置，不能据此声称所有模型都已达到最优。更新连接器的作用与人类监督相对正确标签的收益是不同问题。全部正向、反向和不确定项均保留，当前仍为内部复核版。

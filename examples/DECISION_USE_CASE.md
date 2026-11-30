# 比较决策模型在人类适配前后的增量

这个例子回答一个具体问题。选择决策checkpoint作为起点后，它相对同骨干底座的优势，在人类选择训练后是否仍然存在、增强或减弱。

普通的模型总分表不能直接检验前后差距是否改变。这里使用四份概率和同一组配对抽样，直接计算前后差值。统计量本身是标准配对比较，本包增加的是固定协议、来源去重视图、输入格式与可复算的参考预测，没有声称其他框架不能实现同样计算。

## 先运行已有参考预测

在benchmark目录安装本包后，运行下列命令即可保存完整JSON和中文Markdown，无需图片、模型权重、PyTorch或GPU。

```sh
python examples/run_reference_example.py \
  --bundle bundle --protocol external/low-pass/source_nonoverlap \
  --pair qwen/intern --seed 0 --output results/qwen_intern.json
```

也应查看相反方向的既有结果。

```sh
python examples/run_reference_example.py \
  --bundle bundle --protocol external/uniform-noise/source_nonoverlap \
  --pair lfm/d1 --seed 0 --output results/lfm_d1.json
```

协议可用internal/low-pass、internal/uniform-noise、internal/sketch，或external下面三个相应来源折的full和source_nonoverlap视图。种子可为0、1、2。参考用例只运行已经完整训练的群体模型，不将这些格子当成独立人类实验。

## 输入自己的四份预测

沿用[四文件示例](PAIRED_CHANGE.md)和[概率文件格式](PREDICTIONS.md)，替换before-base、before-decision、after-base、after-decision四个路径。每份均需覆盖相同目标，按固定16类顺序给出归一化自然对数概率。使用固定的来源验证温度，并在输入前完成正反选项的概率平均。

## 阅读报告

报告保留四组状态的NLL、κ、错答案一致率和每图等权正确率，并给出适配前差距、适配后差距和配对变化。每项均报告原2000次刺激与观察者配对抽样的95%区间，外部同一原图的噪声版本一起抽样。没有删除区间含0、反向或未定义项。

NLL的配对变化为正，表示决策模型相对优势减弱。其他三项为负时表示减弱。这与两个模型是否都提高是不同问题，区间含0也不等于证明没有差异。

对人类训练和正确答案训练作用的比较仍须使用对应的监督目标交互。当前例子不能单独识别人类标签特有作用、被试差异或内部视觉机制。这里没有在测试反应上选模型、拟合温度或调整指标。

本包仍是内部复核版，尚未公开发布。


## 完整三个视图

[同一报告串联起点、微调和迁移](DECISION_WORKFLOW.md)提供新的单命令入口，同时支持参考组合和自己的四组预测。原四文件入口及其结果保留。

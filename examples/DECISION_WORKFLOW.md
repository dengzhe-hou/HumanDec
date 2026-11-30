# 用同一报告比较决策模型的起点、微调和迁移

这个例子把三个问题放在一起。决策版在未更新权重时是否优于普通版，双方接受同样的人类视觉选择微调后差距怎样改变，以及该结果是否迁移到独立实验。全部四指标和配对区间保留。

## 直接跑现有参考模型

在评测包根目录安装后，运行下面命令，不需要图片、模型权重或GPU。

~~~sh
python -m pip install .
python examples/run_decision_workflow.py \
  --bundle bundle --reference-pair qwen/intern \
  --fold low-pass --seed 0 --output-dir results/decision_workflow
~~~

一条命令会完成来源留出、外部全量、外部来源不重叠三个视图。打开 results/decision_workflow/REPORT.md 查看人类选择NLL的方向摘要、全部四指标的点和区间，以及两个模型各自的变化。REPORT.json 保留完整结果和预测覆盖。已完成目录不能覆盖。

也保留相反方向的参考例子，不将结论写成所有格子都相同。

~~~sh
python examples/run_decision_workflow.py \
  --bundle bundle --reference-pair lfm/d1 \
  --fold uniform-noise --seed 0 --output-dir results/opposite_example
~~~

两例都使用统一来源人类验证选模。它们是既有模型的评分回放，不是新模型成绩。

## 接入自己的模型

先按 NEW_MODEL.md 分别评测微调前普通版、微调前决策版、微调后普通版和微调后决策版。每个固定checkpoint都只在来源验证集校准，生成上述三个协议的NPZ概率。这样接入新的模型组合，仍沿用固定16类、正反选项平均和原四指标。真实模型运行需要自行获得数据、权重和计算授权，示例不会自动下载或申请GPU。

复制 examples/configs/decision_workflow.json，把name改成自己的模型组合名称，把每个视图的四个路径换成实际预测文件。配置内已有参考路径，可先验证自己的文件接入方式。路径相对当前工作目录解析。

~~~sh
python examples/run_decision_workflow.py \
  --bundle bundle --prediction-config examples/configs/decision_workflow.json \
  --fold low-pass --output-dir results/my_prediction_workflow
~~~

## 怎样读结果

微调前与微调后差距都为决策版减普通版。NLL越低越好，另外三指标越高越好。直接变化是微调后差距减微调前差距，使用同一次重抽样中四个预测的差值，不能用两段区间是否重叠来替代。

NLL的直接变化为正，表示差距向不利于决策版的方向移动。先看普通版和决策版各自变化，才能区分普通版进步更多、决策版退步等情况。含零表示方向尚不明确，不等于两模型等效。

报告包含全部四指标与2000次刺激和观察者配对抽样的95%区间，外部按原图聚类。反向、未定义和不确定结果都保留。格子共享数据和模型，不是独立实验，逐seed区间不包含跨训练种子的总体不确定度。

这个入口评价给定模型，不在外部测试反应上事先选择模型，也不定位内部机制。来源表现好和外部表现好仍须分别报告。四文件最小例子继续保留在 PAIRED_CHANGE.md。

本包仍是匿名审阅准备版，没有公开发布或独立采用的主张。

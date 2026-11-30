# 训练设置对照的最短复算

本包0.4.1接入完整32组seed0对照和16组seed1/2复验，共48配置、144个协议引用。4组既有训练复用12个旧case，44组对应132个训练设置case。本次新增72例，全部1482例中原1410例不变。案例数不是新训练次数或独立样本数。图片与模型权重不在包内。

安装后，下面一条命令比较冻结视觉、10轮日程下的Intern与Qwen人类训练模型，输出全部四指标及原2000次配对抽样的95%区间。

~~~sh
python -m hudec --bundle bundle baseline \
 --case training-checks/external/low-pass/source_nonoverlap/frozen_10-intern-human-low-pass-s0 \
 --case training-checks/external/low-pass/source_nonoverlap/frozen_10-qwen-human-low-pass-s0 \
 --output results/intern-qwen-10epoch.json
~~~

差值为第一个模型减第二个模型。NLL越低越好，其余三项越高越好。把第二个case换为同设置的intern-correct，即比较人类监督和正确答案监督，包括区间含0或方向不同的结果。

全部48配置、旧case引用、选定epoch和三个评分入口在bundle/training_checks_manifest.json。32组seed0与16组复验均已完成验收，pending为0。完整seed0冻结/解冻子矩阵全部保留，seed1/2复验仅覆盖Qwen/Intern冻结视觉的既定范围。

新模型沿用examples/PREDICTIONS.md的16类别概率格式，并使用普通score命令。需要先按来源验证集校准并平均正反选项概率，不在测试上拟合。

~~~sh
python -m hudec --bundle bundle score \
 --protocol external/low-pass/source_nonoverlap \
 --prediction your_model=predictions.npz \
 --output results/your-model.json
~~~

完整训练结果和配对区间在references/training_checks_20261115。NLL分解及20%校准、80%测试诊断保留在references/training_checks_20261114，沿用当时的诊断范围，不混入零目标拟合的普通案例。三轮与十轮分别独立开始并改变学习率衰减日程，不能当成只追加训练更新的干预。所有区间条件于已训练模型和拟合参数，不含跨训练种子不确定度。本包尚未公开发布。

例如把上述case末尾的s0换为s1或s2，可复算相应冻结视觉复验。每次配对仍须来自同一protocol。每个seed的区间都条件于该次拟合，不能当作跨seed总体区间。

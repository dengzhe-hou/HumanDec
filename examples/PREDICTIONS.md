# 为新模型准备输入和输出

`Bundle.requests` 保持原请求结构，当前人类答案不进入请求。下面的根目录由调用者按数据来源替换。先导出请求，再在自己的模型适配器中处理。

```python
from hudec.bundle import Bundle

bundle = Bundle("bundle")
roots = {
    "model-vs-human": "/data/model-vs-human",
    "imagenet16h": "/data/ImageNet16H",
}
for row in bundle.requests("history/low-pass", roots, arm="own_history"):
    # row 包含 id、order、categories 和原生 request。
    # 对 request 计算全部 16 类选项分数，保留实际类别顺序。
    print(row["id"], row["order"], row["request"]["images"])
```

群体协议用 `internal/low-pass` 或 `external/low-pass/source_nonoverlap`，并保留默认 `no_history`。历史协议可选 `no_history`、`own_history`、`other_history`。所有历史组输出相同的目标 trial 编号。

## 保存概率

下面的 `forward_scores` 和 `reverse_scores` 都必须已映射回 `CATEGORIES` 的顺序。来源验证集得到的 `temperature` 在测试时固定。

```python
from hudec.probabilities import average_orders, save_predictions

log_probs = average_orders(forward_scores, reverse_scores, temperature)
save_predictions(
    "predictions.npz",
    target_ids,
    log_probs,
    metadata={"temperature": temperature, "calibration_source": "source-validation"},
)
```

NPZ 包含字符串数组 `ids` 和形状为 `[目标数, 16]` 的 `log_probs`，可附 JSON 字符串 `metadata`。也接受 JSONL，每行有 `id` 与长度为 16 的 `log_probs`。

每行必须是有限且已归一化的自然对数概率。编号不能重复，必须覆盖协议要求的全部目标。允许额外行，但报告会给出未使用行数。群体协议使用图片编号，历史协议使用目标 trial 编号。文件里不应混入原始 logits、仅一个答案或尚未归并的反序列概率。

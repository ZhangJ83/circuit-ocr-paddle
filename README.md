# CircuitRead 1218-0333

CircuitRead 从原理图中读取元件位号、类型、数值和引脚连接，生成 JSON 网表草稿。**当前版本供研究和人工复核使用，不能直接交付自动布线或制板。**

[下载模型与离线推理代码](https://github.com/ZhangJ83/circuit-ocr-paddle/releases/download/1218-0333/CircuitRead-1218-0333.zip) · [SHA-256](SHA256SUMS) · [评测与局限](EVALUATION.md) · [分项指标](metrics.json)

## 方法

导线相交时，是否有结点决定了两条线是否相连。CircuitRead 在 [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) 上采用 Sparse-1280 读取整页和局部图块。双域分解超图先验（DFHP）在视觉特征合并前提取引脚、导线和结点，再通过门控融合把拓扑信息送入解码器。训练时对照原图和断线图，学习区分线条相交与电气连通。

模型含 914,272,666 个参数，经过 16 万条领域预训练、3 万条指令微调和后续全参数训练。下载包附上游 [Apache 2.0 许可](https://www.apache.org/licenses/LICENSE-2.0)和权重修改说明。

## 运行

解压模型包，在解压目录中运行。使用支持 BF16 的 NVIDIA GPU，先安装与本机 CUDA 匹配的 PyTorch。每张图使用独立输出目录。

```bash
python -m pip install -r requirements.txt
python read_joint.py page.png --output result.json
python detail_tiles.py read . page.png review --batch 4
python review_netlist.py review
python review_pin_strips.py page.png --output pins.json
```

`result.json` 保存整页输出。分块网表和待查项分别在 `review/review.json` 和 `review/flags.json`。`pins.json` 列出从矩形器件边缘读出的候选脚号、位置与冲突。它不会自动改线。

## 结果

| 图集 | 整页格式合格 | 整页电路完全匹配 | 分块组网完全匹配 |
|---|---|---|---|
| 真实开发图 | 6/20 | 0/20 | 0/20 |
| 外部示例图 | 0/2 | 0/2 | 0/2 |

开发图分块识别中，位号、类型和值同时正确的元件有 163/378 个，F1 为 42.12%。独立灰度复核给出 765 个候选，701 个同时读对位号、脚号和位置。全部开发图共有 1,847 个引脚，27 张封存图未参与评测。

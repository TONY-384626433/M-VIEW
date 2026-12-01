# SPGCF

面向属性图的多视图自监督对比学习图表示学习（Graph Representation Learning）实现。

本项目以 **[MERIT](https://arxiv.org/abs/2105.05682)**（IJCAI-21, *Multi-Scale Contrastive Siamese Networks for Self-Supervised Graph Representation Learning*）的多尺度对比孪生网络为基础框架，在其之上补充了**自步邻接校正**、**SMIGCL 风格特征增强**、**可切换编码器**与**结构重构监督**，并在 Cora / Citeseer / Pubmed 三个标准引文网络数据集上提供了可直接运行的脚本。

<p align="center">
<img src="./merit.png" width="600">
</p>

<p align="center"><sub>框架示意图来自原论文 MERIT（IJCAI-21），仅作示意。</sub></p>

---

## 方法概览

一次前向过程同时构造三个图视图，并用动量（EMA）目标网络提供对比监督：

| 视图 | 构造方式 |
| --- | --- |
| 原始视图 `adj` | 采样子图 + 对称归一化（`D^-1/2 (A+I) D^-1/2`） |
| 视图 1 `aug_adj_1` | 随机加删边（`aug.aug_random_edge`） |
| 视图 2 `aug_adj_2` | 图扩散卷积 GDC 生成的稠密相似图 `diff`（`aug.gdc`） |

特征侧默认走 SMIGCL 增强：对归一化邻接做 4 阶传播后叠加归一化随机噪声。

损失由三部分构成（`net/mview.py` 中 `MVIEW.forward`）：

```
loss = beta * l_cv  +  (1 - beta) * l_cn  +  recon_structure_loss
```

- `l_cn`：跨网络对比（online predictor ↔ EMA target，`agg_contrastive_loss`），`alpha` 控制两路目标的配比；
- `l_cv`：跨视图对比（三个视图两两 `interact_contrastive_loss`）；
- `recon_structure_loss`：把预测出的节点相似度矩阵回归到真实邻接，作为结构重构监督。

**自步邻接校正（`train.py: self_paced_adj`）** 是本实现相对原论文的主要扩展：把重构相似度矩阵与当前邻接逐元素比对，
`recon > 1-adj_threshold` 判为正、`recon < adj_threshold` 判为负，与原邻接不一致的边累计计数；
连续 `adj_no_update` 轮均被判为错误时，翻转 `history_adj` 中对应位置，实现边权重的渐进修正。

## 与原论文实现的差异

1. **自步邻接校正**：新增 `--self_paced` / `--adj_no_update` / `--adj_threshold`，边权重随训练轮次自适应修正。
2. **结构重构损失**：新增 `structure_reconstruct` 分支，直接使用预测相似度回归邻接。
3. **SMIGCL 特征增强**：新增 `--SIMGCL`，替代原实现的逐维特征丢弃（`--SIMGCL False` 可退回原方式）。
4. **编码器可切换**：`--GIN True` 使用 DGL 的 GIN 卷积；`--MLP_encoder False` 使用带度数 / PageRank 位置编码的 Transformer 替代线性层。
5. **新增 Pubmed 脚本**：`run_pubmed.py`（原实现仅提供 Cora 与 Citeseer）。

## 环境要求

- Python >= 3.8
- PyTorch >= 1.7（**需要 CUDA**，见「已知问题」）
- DGL >= 0.9（代码使用 `dgl.graph` 与 `import dgl.sparse`，原 `requirements.txt` 里的 `dgl==0.6.0` 无法导入）
- NumPy / SciPy / scikit-learn / NetworkX

```bash
pip install -r requirements.txt
```

> `requirements.txt` 中 DGL 与 PyTorch 的版本需与你的 CUDA 版本匹配，请按 [DGL 官方安装页](https://www.dgl.ai/pages/start.html) 选择对应 CUDA 的 wheel 安装。

## 数据集

`data/` 目录已内置 Planetoid 标准划分（`ind.<dataset>.*`）与 `ind.<dataset>.test.index`，无需额外下载：

| 数据集 | 节点数 | 边数 | 类别数 | 特征维度 | 训练 / 验证 / 测试 |
| --- | --- | --- | --- | --- | --- |
| Cora | 2708 | 5429 | 7 | 1433 | 140 / 500 / 1000 |
| Citeseer | 3327 | 4732 | 6 | 3703 | 120 / 500 / 1000 |
| Pubmed | 19717 | 44338 | 3 | 500 | 60 / 500 / 1000 |

GDC 扩散矩阵 `data/diff_<dataset>_<gamma>.npy` **未纳入仓库**（体积约 143MB），首次运行时会由 `train.py` 自动计算并缓存到 `data/`。

## 运行

```bash
# Cora
python run_cora.py

# Citeseer
python run_citeseer.py

# Pubmed
python run_pubmed.py
```

三个启动脚本只是把超参数拼成 `python train.py --key value ...` 再执行。Cora 的等效命令：

```bash
python train.py --device cuda:0 --seed 2021 --data cora --epochs 600 --lr 3e-4 \
  --input_dim 1433 --momentum 0.8 --alpha 0.5 --beta 0.5 --gamma 0.05 \
  --drop_edge 0.2 --drop_feat1 0.5 --drop_feat2 0.5 --GIN True --SIMGCL True
```

评测协议：每 `eval_every` 轮冻结编码器，用训练集节点嵌入训练 L2 正则的 Logistic Regression，在测试集上报告准确率（单次运行，`--runs 1`）。

## 结果

> 待填：请在跑完后把三个数据集的测试准确率（多次运行的均值 ± 标准差）补到下表。仓库内不预置未经实际运行的数值。

| 数据集 | Test Accuracy (%) |
| --- | --- |
| Cora | 待填 |
| Citeseer | 待填 |
| Pubmed | 待填 |

复现实验请固定 `--seed` 并对 `--runs` 取多次运行的平均值，以降低划分与采样带来的抖动。

## 目录结构

```
SPGCF/
├── train.py              # 训练 / 评测主入口（argparse）
├── run_cora.py           # Cora 超参数预设
├── run_citeseer.py       # Citeseer 超参数预设
├── run_pubmed.py         # Pubmed 超参数预设
├── net/
│   └── mview.py          # 三视图孪生网络、EMA、对比与重构损失
├── modules/
│   ├── gcn.py            # GCNLayer + 可选 Transformer 编码器
│   └── GIN.py            # 基于 DGL 的 GIN 卷积与 GIN 编码器
├── utils/
│   ├── process.py        # Planetoid 读取、归一化、稀疏张量转换
│   └── aug.py            # 边 / 特征增强、GDC 扩散、SMIGCL 增强
├── data/                 # Planetoid 数据集（ind.*）
├── merit.png             # 方法框架图（来自原论文）
├── requirements.txt
└── LICENSE
```

## 已知问题

1. **必须使用 GPU**：`utils/aug.py` 的 `SMIGCL_aug_feature_dropout` 与 `train.py` 的 `evaluation` 中写死了 `.cuda()`，在纯 CPU 环境会直接报错。如需 CPU 运行，请把这些 `.cuda()` 改为跟随 `device`。
2. **GIN 多层未验证**：`modules/GIN.py` 中 `h = F.PReLU(h)` 使用了 `torch.nn.functional` 里不存在的 `PReLU`；当 `num_layers > 1` 时会触发 `AttributeError`。默认 `num_layers=1` 时该行不执行，因此不影响本仓库的脚本。如需多层 GIN，请改为 `nn.PReLU` 实例。
3. **内存开销**：`self_paced_adj` 每轮会对邻接做 `to_dense()`，子图采样规模（`--sample_size`，默认 2000）较大时显存占用明显。
4. 本仓库的代码与脚本未在上传环境之外的机器上逐项复验；如遇版本相关的报错，请以上面「环境要求」为准。

## 致谢与许可

本项目基于 **MERIT**（Ming Jin, Yizhen Zheng, Yuan-Fang Li, Chen Gong, Chuan Zhou, Shirui Pan, IJCAI 2021）的公开实现改写，遵循其 **MIT License**（见 `LICENSE`），原版权归 Ming Jin 所有。框架示意图亦来自原论文。

若在研究中使用了本代码或其中的方法，请引用原论文：

```bibtex
@inproceedings{Jin2021MultiScaleCS,
  title={Multi-Scale Contrastive Siamese Networks for Self-Supervised Graph Representation Learning},
  author={Ming Jin and Yizhen Zheng and Yuan-Fang Li and Chen Gong and Chuan Zhou and Shirui Pan},
  booktitle={The 30th International Joint Conference on Artificial Intelligence (IJCAI)},
  year={2021}
}
```

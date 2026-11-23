# Molecular Encoder Fixes

这个仓库从 Colo27 V2 中独立整理了 **MolFormer HF、UniMol2 和 GROVER 的推理修复及 embedding 提取入口**，供合作者和后续项目直接复用。

沿用原预训练 checkpoint，不重新训练可学习参数。当前验证范围是**冻结推理与原始 embedding 提取**；微调和预训练需要另行验证。

[English README](README.md) · [设计说明](docs/design.md) · [项目接入](docs/integration.md) · [验证说明](docs/validation.md)

## 从哪里找到修正版

| 模型 | 修正版源码 | 修复与模型准备说明 | 可运行 Notebook | 验证说明 |
| --- | --- | --- | --- | --- |
| MolFormer HF | [molformer.py](src/molecular_encoder_fixes/molformer.py) | [MolFormer](docs/molformer.md) | [MolFormer 入门](notebooks/Quickstart_MolFormer.ipynb) | [验证指南](docs/validation.md) |
| UniMol2 84M / 1.1B | [unimol2.py](src/molecular_encoder_fixes/unimol2.py) | [UniMol2](docs/unimol2.md) | [UniMol2 入门](notebooks/Quickstart_UniMol2.ipynb) | [验证指南](docs/validation.md) |
| GROVER | [grover.py](src/molecular_encoder_fixes/grover.py) | [GROVER](docs/grover.md) | [GROVER 入门](notebooks/Quickstart_GROVER.ipynb) | [验证指南](docs/validation.md) |

| 模型 | 本仓库修正的运算 | 输出说明 |
| --- | --- | --- |
| MolFormer HF | 固定冻结推理时实际使用的随机特征映射，核对模块确定性状态与矩阵身份 | 固定 HF 模型与原提取池化路径，768D |
| UniMol2 | 屏蔽 padding key；外积与三角乘法均按各分子自身有效长度缩放 | 最终 CLS：84M 为 768D，1.1B 为 1536D |
| GROVER | 邻居聚合求和前，清零 `index == 0` 的 padding 贡献 | `hidden_size=800` 时，`both` 为 3200D；加 200D RDKit 描述符为 3400D |

MolFormer legacy 路径存在历史审计，但**首版独立包只提供 HF 完整后端**，对应名称为 `molformer_hf`。

GROVER 的实际维数从传入的 checkpoint 推导。3200D／3400D 适用于 `hidden_size=800`，其它权重的模型表征维数可能不同。公开权重也不能自动当作历史项目中使用的同一文件。

UniMol2 保留生产版预处理语义：超过 `max_atoms` 时，上游使用全局 NumPy 随机状态裁剪原子；`feature_seed` 控制构象生成，并没有固定这一步裁剪。因此稳定性结论限于不触发裁剪的输入，或复用同一份已准备特征的比较。确定性裁剪需作为另一个版本的改动处理。

## 如何使用

建议每个模型使用自己的 Python 环境。优先打开上表对应的 Notebook，填写模型、缓存与输出路径，顺序运行控制单元。计算逻辑保留在 `.py` 中。

各模型依赖见 [MolFormer](environments/molformer-requirements.txt)、[UniMol2](environments/unimol2-requirements.txt)、[GROVER](environments/grover-requirements.txt)。PyTorch 的安装版本应与执行机器的驱动和 CUDA 条件匹配；这些文件不能替代新机器上的实际导入与模型检查。

复现 UniMol2 历史环境时使用独立 Python 3.10；其它 Python 版本需要重新验证。

在对应模型环境中，从仓库根目录安装公共接口：

```bash
python -m pip install -e .
```

这一步安装本仓库公共接口和命令入口；模型依赖及权重还需按对应说明准备。

```python
from molecular_encoder_fixes import create_encoder

encoder = create_encoder("molformer_hf", cache_dir="/path/to/model_cache")
result = encoder.encode(["CCO", "c1ccccc1", "CC(=O)O"], batch_size=32)

print(result.embeddings.shape)
print(result.valid_mask)
print(result.errors)
```

请将示例缓存路径换成执行机器上的实际目录。

Notebook 可以通过 `MODEL_PYTHON` 调用已有模型环境，也可以设置 `SETUP_ENVIRONMENT=True` 创建独立环境。创建时使用当前 Notebook kernel 的 Python，不会另外安装 Python；准备 UniMol2 历史配方前应选择 Python 3.10 kernel。默认 PyTorch 下载源用于 CPU smoke，GPU 运行需显式选择兼容的 CUDA 构建。后续提取和稳定性检查在选定解释器中运行，日志仍在 Notebook 中显示。

## 输出与失败分子

| 字段 | 含义 |
| --- | --- |
| `embeddings` | `[N, D]` 的 float32 原始向量；失败行是占位值 |
| `valid_mask` | `[N]` 的布尔值，表示该行是否成功得到有限的模型输出 |
| `errors` | 长度为 `N`；成功为 `None`，失败为错误文字 |
| `metadata` | 模型、权重、修复和提取配置的身份信息 |

输出保持输入行数和顺序。失败分子的占位值必须配合 mask 使用，不能参与标准化、IPCA 或下游训练。`valid_mask` 表示推理成功，不等于对分子化学有效性的全面认证。

模型加载和环境错误会使初始化停止；OOM 属于资源失败，不能悄悄归为坏分子。

## 命令入口

```bash
mef info
mef extract --model molformer_hf --input examples/smiles.csv --output outputs/molformer.npz --batch-size 32
mef compare outputs/reference.npz outputs/candidate.npz --atol 0.0002 --relative-l2-tol 0.0001
```

三条命令分别检查入口与环境、提取带行身份和 mask 的原始向量、比较相同行身份的两份结果。上述容差示例来自 MolFormer 历史审计；其它模型应使用对应实验事先明确的容差。

更多调用方式见[接入说明](docs/integration.md)。

## 验证结论应如何理解

历史模型审计按项目实际用途记为**基本通过**。UniMol2 的微小浮点残差仍保留在审计记录中，因此不宣称逐位一致。

独立拆分属于一次新的代码改动。[validation_report.json](reports/validation_report.json) 记录本次检查，真实权重 CPU 小样本结果单独保存：

| 本次真实权重检查 | 结果与范围 | 报告 |
| --- | --- | --- |
| MolFormer HF | 5 个真实分子、768D；改变 batch、逆序和重新加载的绝对差／相对 L2 均为零；与仅适配 CPU 设备的 Colo27 V2 原提取逻辑也完全一致 | [MolFormer CPU](reports/molformer_cpu_smoke.json) |
| UniMol2 84M | 5 个真实分子，固定预处理特征；batch 1／3／5 及逆序下，与相同执行条件的 Colo27 V2 原逻辑差异均为零；独立 batch／顺序差异低于历史门槛 | [UniMol2 84M CPU](reports/unimol2_84m_cpu_smoke.json) |
| GROVER 公开 base 权重 | 8 行输入含 2 行非法输入，6 行成功得到 3400D；batch／顺序最大绝对差 `3.8147e-6`；增加 5 列 padding 后修正版差异为零，恢复旧聚合则重现缺陷 | [GROVER CPU](reports/grover_cpu_smoke.json) |

UniMol2 CPU smoke 使用有限的 Python 3.12 兼容环境，其中 pandas 版本不满足旧包声明的 `pandas<2`；这证明的是所记录的小样本推理，不代表完整依赖环境验收。历史 Python 3.10 配方保持不变。

GROVER 本次使用官方公开 base 权重，SHA-256 以 `47e09588` 开头，与历史 Colo27 中以 `78bab62e` 开头的文件不同。因此本次验证证明公开权重上的修复推理与 padding 复现，不宣称已经完成历史权重及其描述符环境的迁移等价验证。

上述 CPU 检查尚未覆盖 CUDA／GPU、UniMol2 1.1B，也不替代新的 500 分子审计。扩展验证入口为 [Independent_Validation.ipynb](notebooks/Independent_Validation.ipynb)，具体步骤见[验证指南](docs/validation.md)。

## 与当前项目的关系

基底为网盘中的 `al-onthefly-molecule-v2-colo27`，并对照冻结 embedding 审计中的修复实现。[来源记录](provenance/) 保存拆分时使用的文件身份。

本仓库负责从分子输入到原始 embedding 与失败 mask；AL、IPCA、数据集标签、分片调度和集群管理继续由使用它的项目负责。权重和数据单独管理。此次整理不会修改已有 Colo27/AL 项目。


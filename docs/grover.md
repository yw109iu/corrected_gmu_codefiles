# GROVER：独立冻结提取与邻居 padding 修复

本模块把已审计的 GROVER 邻居聚合修复独立出来，直接调用外部 GROVER 源码。它不依赖原 AL 项目、audit 包、Notebook、IPCA、数据分片或特定机器目录。模型参数沿用调用者提供的 checkpoint；不重新训练。

## 修复位置与数学含义

GROVER 的邻居表使用整数 `0` 补齐。虽然输入特征的第 0 行最初为零，后续隐藏变换不保证隐藏向量 `H[0]` 始终为零。原公共函数把所有索引对应的隐藏向量相加，使 padding 数量产生额外消息：

$$
\operatorname{Agg}_{\mathrm{old}}(H,I)_v
=\sum_{k=1}^{L} H_{I[v,k]}.
$$

本模块根据**整数索引是否为 0**屏蔽整条隐藏向量，再求和：

$$
\operatorname{Agg}_{\mathrm{fixed}}(H,I)_v
=\sum_{\substack{1\le k\le L\\I[v,k]\ne0}}H_{I[v,k]}.
$$

```python
neighbors = feature.index_select(0, index.reshape(-1))
neighbors = neighbors.reshape(*index.shape, feature.shape[1])
padding_mask = index.eq(0).unsqueeze(-1)
return neighbors.masked_fill(padding_mask, 0).sum(dim=1)
```

修改不会清除真实原子／键向量中的合法数值 `0`。全 padding 的邻居行返回全零向量。原模型的反向键扣除、残差、激活、读出和权重保持原逻辑。

这处修复作用于公共邻居聚合，因此同时覆盖 `MPNEncoder` 的消息传递，以及 `GTransEncoder` 的最终原子／有向键表示聚合。**输入 shuffle 不能代替 padding 修复**；改变批内顺序也未必改变邻居宽度。

## 源码与权重准备

需要一个 [官方 GROVER 源码 checkout](https://github.com/tencent-ailab/grover)，以及可信、包含 `args` 和 `state_dict` 的 GROVER checkpoint。源码及权重均由调用者在本地准备；模块不会自动下载或修改它们。

当前实现核对了官方 `grover/util/nn_utils.py`、`grover/model/layers.py`、`grover/model/models.py`、`grover/data/molgraph.py` 与原项目的 `grover_infer.py`、`grover_features.py`、`graphs_audit.py`。核对日期：2026-11-22。官方 `nn_utils.py` 的 Git blob SHA 为 `b67bc3243587236623fbd2af9a245d3029845009`；这是**文件 blob 标识，不是仓库 commit 或 checkpoint 哈希**。

推荐把实际 checkout 固定到核验过的 commit。运行结果的 `metadata.repo_commit` 记录当前 Git HEAD；无 Git 信息时返回 `None`。该字段不能证明工作区没有额外修改。补丁遇到未知聚合实现时主动报错，避免覆盖未经检查的上游变更。

本次真实 CPU 验证固定使用官方 commit **`40b6d97098e4508687912f3c05eca369fc2c6213`**。权重来自该版本 [官方 README](https://github.com/tencent-ailab/grover/blob/40b6d97098e4508687912f3c05eca369fc2c6213/README.md) 提供的 [GROVER_base 下载链接](https://drive.google.com/file/d/1hiGwOzoRfbJQPWj0V_mtOffsqIIAMgjl/view)，文件 SHA-256 为：

```text
47e095880d71baf29ea6f6253473cd56d5406213fa82959c6e14ea469e06b1de
```

该公开 base 权重与 Colo27 项目历史审计的 `78bab...` 权重**不是同一个文件**。本次 smoke 证明这份公开权重可通过独立接口执行，不能据此声称历史 checkpoint 的迁移等价已经验证。需要历史权重时，传入历史文件并指定它的完整 `expected_checkpoint_sha256`，再执行相应全模型审计。

checkpoint 采用 GROVER 历史格式，其中包含 `argparse.Namespace`，因此加载时显式使用完整 PyTorch 反序列化。只传入自己信任的权重文件。可使用 `expected_checkpoint_sha256` 要求匹配指定权重；模块始终计算并返回实际 SHA-256。公开下载的同名 checkpoint 不自动等同于项目历史审计权重。

与原官方 `load_checkpoint` 的宽松匹配不同，本模块要求指纹模型的**每一个所需学习参数 tensor**都存在、形状相同且加载后数值一致。训练任务的额外输出头可以忽略；缺失或不匹配的学习参数会报错，不留下随机初始化参数继续运行。

公开 GROVER_base 权重省略两项可确定恢复的信息：`args.dropout` 在冻结 `eval()` 下默认取 `0.0`；`readout.cached_zero_vector` 是上游明确 `requires_grad=False` 的固定零向量，允许按目标形状补为零。除此之外不补建缺失 tensor。两项恢复分别记入 `metadata.checkpoint_argument_defaults` 和 `metadata.initialized_fixed_zero_constants`；不能将这个固定常量解释成随机初始化的学习参数。

## 环境

先安装 [候选依赖范围](../environments/grover-requirements.txt)，再安装本仓库：

```bash
python -m pip install -r environments/grover-requirements.txt
python -m pip install -e .
```

PyTorch 的 CPU/CUDA wheel 需与目标机器匹配。该依赖文件是供目标机器验证的版本范围，**不是完整锁定环境，也不表示范围内每个组合都已测试**。本次真实 CPU smoke 在独立 venv 中使用 Python 3.12.14、PyTorch 2.5.1+cpu、NumPy 2.3.5、RDKit 2026.9.2、descriptastorus 2.8.0；具体版本以报告为准。也可从独立 Python 3.10/3.11 环境开始验证。上游模块的导入关系可能仍会触及描述符注册代码，因此 `include_rdkit=False` 不构成对全部第三方描述符依赖均可卸载的保证。

本模块顶层仅导入标准库与 NumPy；PyTorch、RDKit、GROVER 和 descriptastorus 延迟加载。即使未安装这三个模型的依赖，仍可导入本仓库的基础结果契约和检查代码。

## 提取接口

```python
from molecular_encoder_fixes.grover import GroverEncoder

encoder = GroverEncoder(
    repo_path="/absolute/path/to/grover",
    checkpoint="/absolute/path/to/grover_checkpoint.pt",
    device="cuda:0",             # 也可为 "cpu"；None 自动选择
    fingerprint_source="both",  # "atom"、"bond"、"both"
    include_rdkit=True,
    # expected_checkpoint_sha256="完整的64位SHA256",
)
result = encoder.encode(["CCO", "invalid_smiles", "CCN", "CCO"], batch_size=32)

print(result.embeddings.shape)
print(result.valid_mask)
print(result.errors)
print(result.metadata["checkpoint_sha256"])
```

准确签名：

```python
GroverEncoder(
    repo_path, checkpoint, device=None,
    fingerprint_source="both", include_rdkit=True,
    *, expected_checkpoint_sha256=None,
)
encoder.encode(smiles, *, batch_size=32) -> EncodingResult
```

模型只加载一次，可以连续调用 `encode`。目前支持 CPU/CUDA；不承诺 MPS 或其它设备。上游使用未指定编号的 `.cuda()`，本模块在相应计算段使用所选 CUDA device context，确保 `cuda:1` 等设备选择有效，而不会永久改变进程默认设备。

## 3200D 与 3400D 的区别

官方 `GroverFpGeneration.forward` 分别对原子／有向键表示进行分子内平均池化，再按 `fingerprint_source` 拼接：

| 设置 | 神经表示维度 | 拼接 200 个归一化描述符后 |
|---|---:|---:|
| `atom` | `2 × hidden_size` | `2 × hidden_size + 200` |
| `bond` | `2 × hidden_size` | `2 × hidden_size + 200` |
| `both` | `4 × hidden_size` | `4 × hidden_size + 200` |

本项目历史 checkpoint 的 `hidden_size=800`，因此 `both` 为 3200D 纯神经表示，`include_rdkit=True` 后为 3400D。**3400D 包括独立计算的 RDKit 2D 描述符，并非全由神经网络产生。** 其它 checkpoint 的维度由其实际参数推导；本模块不把所有 GROVER checkpoint 固定解释为 3400D。

描述符使用 `descriptastorus.RDKit2DNormalized`，去掉第一个成功标志后取 200 个值。保留项目历史 NaN-to-zero 规则；不拟合新 scaler。描述符失败、长度错误或含无穷值的分子记为失败行。

## 独立使用修复函数

```python
from molecular_encoder_fixes.grover import apply_grover_fix

report = apply_grover_fix(repo_path="/absolute/path/to/grover")
# 随后可以用自己的代码构造 GROVER 模型并提取。
```

`apply_grover_fix(repo_path=None) -> dict` 是**显式、当前 Python 进程内**的补丁；`GroverEncoder` 会自动调用。省略 `repo_path` 时使用当前 Python 可导入的 GROVER。重复调用是幂等的。

正确调用时机是**构造模型、导出 TorchScript／编译模型，以及开始推理之前**。补丁先导入并检查 canonical utility、layers 和 models，再把所有已加载 `grover.*` 模块中指向旧函数的静态别名同步替换。这样既覆盖消息传递，也覆盖最终聚合。后续从 canonical utility 导入会得到修复函数。它不修改第三方包外部先前缓存的局部函数引用、闭包、已编译图或其它进程；这些调用者应先补丁后导入／构造。

如果进程已加载来自另一份 checkout 的 `grover`，本模块报错，要求使用新 Python 进程。它不会从 `sys.modules` 强行移除已使用的模型。

需要永久修改一份已固定的上游 checkout 时，可以在启动 Python 前应用 [可审查 diff](../patches/grover.patch)：

```bash
git -C /absolute/path/to/grover apply --check /absolute/path/to/molecular-encoder-fixes/patches/grover.patch
git -C /absolute/path/to/grover apply /absolute/path/to/molecular-encoder-fixes/patches/grover.patch
```

该 diff 在导入前修改公共函数；新进程中的静态导入会自然取得修复版本。`apply_grover_fix` 也支持该 diff 标记的版本，并再次运行非零 padding 行的语义探针。不要把同一 diff 重复应用到已修改的 checkout。

## 失败与行序契约

输入的每个位置都有输出行；重复 SMILES 仍是独立行，顺序与输入一致。非法／空 SMILES、无重原子分子以及可识别的逐分子预处理错误，对应 `valid_mask=False`、含原因的 `errors[i]` 和全 NaN 的占位向量。单个模型输出行出现非有限值时也按失败行处理。

空输入返回 `(0, output_dim)`。成功行必须全为有限值，且 `errors[i] is None`。下游必须先按 `valid_mask` 筛选；不能把失败行当作真实零向量参与 AL、均值或降维拟合。

依赖缺失、配置错误、权重不完整、模型 forward 错误以及 OOM 会向调用方抛出；不会被静默标成“坏分子”。本模块没有自动 OOM 回退或吞吐率探针；调用方可在显式处理 OOM 后降低 batch size 重试。

## 本次验证范围

本次可执行检查包含：非零 `feature[0]` 下的 padding 宽度不变性、全 padding 行、静态别名覆盖、补丁幂等、未知实现拒绝、checkout 冲突、失败行／重复行／顺序、空输入、非有限输出，以及 OOM 传播。轻量测试使用 NumPy 协议替身，验证接口行为；可选 PyTorch 测试使用真实张量并检查 padding 行梯度为零。

```bash
python -m pytest tests/test_grover.py -q
```

本次使用 PyTorch `2.5.1+cpu` 运行了真实 CPU 张量合成测试；本模块测试为 **13 passed**。随后安装了独立测试环境，并使用上述官方预训练 GROVER_base 完成真实端到端验证，详见 [grover_cpu_smoke.json](../reports/grover_cpu_smoke.json)。测试使用 8 行输入，包括 2 个无效输入、单重原子分子和重复 SMILES；全部输出行序、mask 和错误信息符合契约。

| 真实 CPU 检查 | 结果 |
|---|---|
| checkpoint 加载 | 106 个模型权重 tensor 全部精确加载；另补建 1 个固定非学习零常量 |
| `both + include_rdkit=True` | `(8, 3400)`，6 成功／2 失败 |
| `include_rdkit=False` | `(8, 3200)`，与 3400D 输出前 3200 维逐值相同 |
| batch size 1／3／8 | 最大绝对误差 `3.8146973e-6`，通过 `atol=rtol=1e-5` |
| 输入顺序打乱后重新对齐 | 最大绝对误差 `3.8146973e-6`，通过相同容差 |
| 额外增加 5 列零索引邻居 padding | 修复后的完整模型输出最大绝对误差 **0** |
| 测试中临时恢复旧聚合，再增加相同 padding | 完整模型最大绝对差 **1.5565581**，相对 L2 差 `0.0879731`，明确触发旧问题 |
| 末 200 维与独立归一化描述符 | 逐值相同 |
| 缺失学习 tensor／错误 checkpoint SHA-256 | 均主动拒绝 |

以上是公开 base 权重的小样本 CPU 验证；未执行 CUDA／GPU、EN50K／ENHITS 全量提取、AL／recall 或另一份历史权重的迁移等价验证。当前描述符版本与历史环境也可能不同，不能把本次结果解释为历史 200D 描述符已逐值复现。`patches/grover.patch` 已对本次取得的官方 `nn_utils.py` 通过 `git apply --check`。

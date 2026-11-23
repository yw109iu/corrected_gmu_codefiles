# 从这里开始：Molecular Encoder Fixes v0.1.0

这个目录提供独立的 MolFormer HF、UniMol2 84M／1.1B 和 GROVER 修复代码，可用于合作者及后续项目。

## 直接找到修正版

| 模型 | 修正版代码 | 模型与修复说明 | 运行 Notebook |
| --- | --- | --- | --- |
| MolFormer HF | [molformer.py](https://drive.google.com/file/d/1b7sN17R6uEHZd2BIay8pnSi_G8uFg3_T/view?usp=drivesdk) | [说明](https://docs.google.com/document/d/1qKSEOW7f58wrPHRW5ZtylBERyqHUHvrp/edit?usp=drivesdk&ouid=102416739608183800468&rtpof=true&sd=true) | [打开 Notebook](https://drive.google.com/file/d/1gdoY6XlYFOw0sBhe7EQ92HfvnvYDVaMf/view?usp=drivesdk) |
| UniMol2 84M／1.1B | [unimol2.py](https://drive.google.com/file/d/1iB5JlNJde5-6eiT8tuZ-f5GBkGH4M2-_/view?usp=drivesdk) | [说明](https://docs.google.com/document/d/1qAkswlJlm8A8qtTAOdQxdMuDeqOo7QZi/edit?usp=drivesdk&ouid=102416739608183800468&rtpof=true&sd=true) | [打开 Notebook](https://drive.google.com/file/d/1DnDEPwvuLUH1R0VQdYXsA9EdiugXEqIl/view?usp=drivesdk) |
| GROVER | [grover.py](https://drive.google.com/file/d/131U5tT7TowRPi9xXqTKYWN62yUExOWf8/view?usp=drivesdk) | [说明](https://docs.google.com/document/d/1FDeOlcFtIswS8ImlukytpvfOqupHCr-U/edit?usp=drivesdk&ouid=102416739608183800468&rtpof=true&sd=true) | [打开 Notebook](https://drive.google.com/file/d/1CzjvcyMiktdpodwukDmVxnnYAqQxc6ig/view?usp=drivesdk) |

这些是模型修复的独立实现；运行所需的官方模型包、上游源码与权重按各模型说明准备。Notebook 可以创建／选择独立模型环境；GROVER 还提供公开源码与测试过的公开 base 权重准备开关。

## 下载完整版本

- [完整源码 ZIP](https://drive.google.com/file/d/1oiztvfwyXOqFMo3iMDFI8LzHwX4to8CF/view?usp=drivesdk)：保留目录结构，适合下载到本地或服务器。
- [Python 安装包](https://drive.google.com/file/d/1bfaTmOA5VpyEfqI4QyTZBXVBWpVgNAjn/view?usp=drivesdk)：安装独立接口；模型特定依赖另按说明准备。
- [Git bundle](https://drive.google.com/file/d/1Y1mcrUKwQsTL-3qgpleWWikxLAry4DPU/view?usp=drivesdk)：包含 main、v0.1.0 及初始提交，可作为独立 Git 仓库克隆。
- [版本与 SHA-256 清单](https://drive.google.com/file/d/1nXoGZGHn9VkVh0sOboldbzSKgwTqbayN/view?usp=drivesdk)。

下载 ZIP 后，里面 README 的相对链接用于本地／GitHub 阅读。本文件使用网盘绝对链接，方便直接在当前目录中找到文件。

## 阅读与验证

先读 [中文 README](https://docs.google.com/document/d/1KKqNF4jJgq7HlF-KRC-tD_7hTdyib-rG/edit?usp=drivesdk&ouid=102416739608183800468&rtpof=true&sd=true) 或 [English README](https://docs.google.com/document/d/1HYEbVh-Vq5z8w-uHLvIbyxiTZbql8Kwc/edit?usp=drivesdk&ouid=102416739608183800468&rtpof=true&sd=true)。
项目接入方式见 [接入说明](https://docs.google.com/document/d/1sv8ncvkM9yJ5yzIEVT-bBQVUNqlInx-5/edit?usp=drivesdk&ouid=102416739608183800468&rtpof=true&sd=true)；跨批与迁移对照见 [独立验证 Notebook](https://drive.google.com/file/d/1_mpVRZtVAfH2Zs1StPQjlSEvxYVTkopC/view?usp=drivesdk)。

本次 47 项回归测试全部通过，MolFormer HF、UniMol2 84M、公开 GROVER_base 均完成真实权重 CPU 小样本验证。详见 [验证总报告](https://drive.google.com/file/d/1ZOl6hsvmGNrAgQOnCQKOpdahxVG6mr9Q/view?usp=drivesdk)。

GPU、UniMol2 1.1B 实际推理以及完整历史 500 分子审计尚未执行。UniMol2 的 Python 3.12 CPU smoke 存在已记录的旧版 pandas 依赖约束边界；公开 GROVER_base 权重与历史项目文件不同，不能据此宣称历史权重的迁移等价。这些边界在对应报告中保留。

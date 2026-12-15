# UTVocal

UTVocal 是一个面向 UTAU 声库的神经歌声合成引擎项目。目标是让用户在导入声库后完成一次预处理，在编辑器里预览和修改自动音高，再按乐句快速合成歌声。首选宿主为 [UTvTU](https://github.com/XKLMY-hi/UTvTU)。

## 当前进度

已用日语 UTAU 连续音声库和[原创 UST 乐句](examples/sora.ust)合成五秒歌声。命令行支持先导出音高建议，再加载手改曲线渲染 48 kHz WAV。当前原型按别名选取已有发音，通过声学特征时长映射与神经谐波解码生成新旋律。自动滑音和颤音采用规则，尚未实现独立音色编码、缺音补全或 UTvTU 接入。

从[乐谱合成和复现说明](docs/phrase.md)开始。前期实验见[音高与增益编辑](docs/pitch-control.md)、[声库工具和基础模型](docs/foundation.md)及[本地环境与首轮实验](docs/phase0.md)。

首轮验证以日语 CV、VCV、零散采样和已有发音设计的无生物音源为主。GPU 档的目标是预处理和音高预测完成后，两秒内生成完整的五秒乐句。CPU 档保留本地离线合成能力。

## 运行现有实验

当前研发以[数值验证与回归对照](docs/numeric-validation.md)为主。固定模型和素材，按发音、音阶、移调和时长分组。该流程只输出 JSON 指标，无需试听。

[元音可分性与音高解耦实验](docs/decoupling.md)记录了编码读出、解码输入交换、跨音高频谱测量和留出假名验证。实验分支尚未接入默认合成路径。

在安装了 NumPy、SciPy、SoundFile 和 PyTorch 的 Python 环境中，从仓库根目录执行以下命令。这些测试使用合成数据，无需下载声库或权重。

~~~powershell
python -m unittest discover -s tests -v
python experiments/utvtu_timeline.py
python experiments/test_phase0.py
python experiments/codec_budget.py --device cpu --threads 4 --runs 30
~~~

- [离线测试](tests)覆盖 UST 时间轴、CV/VCV 选样、特征缓存、手改音高、编解码、数据集隔离和训练断点续跑。
- [时间轴测试](experiments/utvtu_timeline.py)检查变速、前导时间、音高单位和 48 kHz 到 44.1 kHz 的转换。测试独立运行，不启动 UTvTU。
- [编解码测试](experiments/test_phase0.py)检查声学分析、神经网络梯度、数据完整性和重复评估。
- [解码器计时](experiments/codec_budget.py)使用随机权重。具备研究检查点与声库后，可用[整句评测](experiments/check_phrase.py)测量预处理后的乐谱渲染时间。

扫描本地声库无需模型权重。将下方目录改为自己的声库路径，输出文件须位于声库之外且尚未存在。

~~~powershell
python -m utvocal scan "voicebanks/MyBank" outputs/bank.json
python -m utvocal --help
~~~

## 设计文档

| 主题 | 文档 |
| --- | --- |
| 产品范围与验收 | [需求](docs/requirements.md) · [研发路线](docs/roadmap.md) |
| 声库与角色身份 | [音色表示](docs/timbre-architecture.md) · [编码器训练与解耦](docs/timbre-training.md) |
| 歌声生成 | [混合声学表示](docs/acoustic-representation.md) · [神经音频编解码器](docs/neural-codec.md) |
| 编辑器与数据 | [UTvTU 接入及素材候选](docs/utvtu-integration.md) |

## 数据与许可

项目计划开源，具体许可证待定。代码、模型权重和第三方声库分别管理授权。建议将本地素材放入 `data/` 或 `voicebanks/`，将训练产物放入 `checkpoints/` 或 `outputs/`。这些目录已列入 Git 忽略规则。

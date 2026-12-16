# UTVocal

**把日语 UTAU 声库导入一次，从 UST 预测可编辑的演唱曲线，再合成 48 kHz 歌声。**

UTVocal 是一个神经歌声合成研究原型。它把自动调教与声音生成分开，方便在听到整句之前先看音高，也方便固定同一条调教比较不同声库。目前可用 Python 命令行或本地常驻进程运行。

[首轮评测](docs/svs-results.md) · [导入声库与调教](docs/svs-local.md) · [训练与导出](docs/svs-pretrain.md) · [模型选型](docs/svs-selection.md) · [全部研究文档](docs/README.md)

> **仓库不含训练集、个人声库、模型权重或试听录音。** 下面的 CPU 自检用程序生成的信号跑通全流程。要听到训练后的歌声，需要另行训练并导出模型。

## 一句歌是怎样生成的

1. **导入音色。** 从日语单音（CV）或连续音（VCV）声库中找出稳定元音，按音区汇总成一组 5 × 32 的音色参数。可另行提取个人起音和音高习惯。
2. **预览调教。** 从歌词、音符和上下文预测起音、连音、跳进、强弱和持续音。音高每 5 ms 一个点。用户可以修改曲线并将其交回引擎。
3. **生成波形。** [乐谱网络](utvocal/svs/score_model.py)预测声学控制，[波形网络](utvocal/svs/wave.py)用周期激励和噪声生成 48 kHz 单声道音频。提供完整音高曲线后，渲染会直接使用这条曲线。此时无需打开声库录音，也无需安装 UTAU 或调用它的重采样器。

可编辑的五条表情曲线为张力、力度、声带紧张度、性别和气声。张力调节明亮度与冲劲，声带紧张度调节从松弛到挤压的质感。各项控制的声学响应见[实测记录](docs/svs-results.md)，听感上的独立性仍需验证。

## 快速开始

以下命令在 Windows x64、Python 3.12 和 PowerShell 下验证。安装依赖后，示例无需联网。使用 GPU 时，先安装与显卡环境匹配的 PyTorch 2.7.1，再安装其余依赖。

~~~powershell
git clone https://github.com/XKLMY-hi/UTVocal.git
cd UTVocal
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
~~~

### 没有声库或权重时，先跑 CPU 自检

~~~powershell
& $py -m utvocal.svs rehearse --out runs/quickstart --device cpu --micro 1 --threads 2 --rounds 3
& $py -m utvocal.svs plan examples/sora.ust outputs/quick/plan.json --model runs/quickstart/inference --threads 2
& $py -m utvocal.svs render examples/sora.ust outputs/quick/demo.wav --model runs/quickstart/inference --pitch outputs/quick/plan.json --threads 2
~~~

`rehearse` 用[微型配方](recipes/svs_fixture.json)让两个网络各训练 4 步，中途保存并恢复断点，最后导出自检模型。检查报告在 `runs/quickstart/check.json`。后两条命令把示例曲 [そらにひびくうた](examples/sora.ust) 转成 1,000 个音高点和 5 秒 WAV。**这段音频仅用来检查程序能否正常运行。**

命令会拒绝覆盖已有输出。再次运行时请更换输出目录或文件名。完整回归测试可用 `& $py -m unittest discover -s tests -v` 运行。

### 使用自己的声库和已训练模型

把有权使用的日语声库放在 `voicebanks/MyBank/`。仅扫描声库可以直接运行第一条命令。其余命令假设已按[训练说明](docs/svs-pretrain.md)导出模型，将配套的 `model.json`、`field.json`、`networks.pt` 放在 `models/first/`。

~~~powershell
& $py -m utvocal scan "voicebanks/MyBank" local/bank.json
& $py -m utvocal joint-profile "voicebanks/MyBank" local/voice.json --field models/first/field.json
& $py -m utvocal.svs plan examples/sora.ust local/plan.json --model models/first --threads 2
& $py -m utvocal.svs render examples/sora.ust local/song.wav --model models/first --profile local/voice.json --pitch local/plan.json --threads 2
~~~

- **换音色**时重新导入声库，保留同一份 `plan.json` 即可比较。若别名带有音阶后缀，导入时指定 `--suffix _G4`，或参照[多音阶导入说明](docs/svs-local.md)。缺少独立元音的连续音声库可试用[换库试听脚本](docs/svs-results.md#同谱换声库与末步试听)。
- **改音高**时编辑 `plan.json` 中的 `cents_from_A4`，增加 100 表示升一个半音。保留数组长度。修改歌词或音符后需重新生成预览。
- **调表情**时可在示例的 `render` 命令末尾加 `--expressions examples/sora.expression.json`。若已按[首轮方案](docs/svs-selection.md)导出演唱模块，可在 `plan` 阶段试用 `--vibrato-scale 0.25` 减弱长音颤动。

## 首轮训练学到了什么

单张 V100 完成了乐谱网络 18,000 步和波形网络 120,000 步的训练。训练录音共 15.16 小时，其中有独立日语乐谱监督的歌声只有两位歌手、87 首、36.78 分钟。

| 问题 | 实验结果 |
| --- | --- |
| 自动调教能改善连音吗？ | 固定合成器和音色，只替换规则音高。21 首留出曲的连音误差都下降了。在共同可测的 11,910 个连音窗上，平均改善 8.59 音分，95% 区间为 6.52–10.57。 |
| 哪些地方唱得还不够好？ | 同一对照中，音符内部误差增加 3.05 音分。在另 22 位歌手的资料上，模型给过多长音加了颤音。收尾也偏晚、偏亮。 |
| 为什么默认评测用较早的权重？ | 波形频谱损失在第 83,000 步最低，但直接换用这组权重后，低音区更容易混淆 /i/ 与 /e/。首轮评测沿用预先锁定的[波形 10,000 步与乐谱 2,000 步](recipes/svs_first_lock.json)。 |

音高误差按窗截断到 200 音分，先按曲计算，再对两位歌手等权平均。以上连音结果衡量自动调教本身。与原版 UTAU 比较时，双方的音高检出率也会影响分数。现阶段尚无盲听证据证明整体听感优于原版。详见[共同可测窗、同调教对照与跨歌手测试](docs/svs-results.md)。

### 五秒乐句的本地速度

常驻进程预热后，每项测量 30 次。合成计时从已有音高曲线开始，包含完整 48 kHz 音频回传。首次导入声库、宿主混音和写盘另计。

| 设备 | 启动与预热 | 音高预览 P95 | 合成中位数 | 合成 P95 |
| --- | ---: | ---: | ---: | ---: |
| GTX 1050 Ti 4 GB | 8.20 秒 | 26 ms | 126 ms | 133 ms |
| Core i5-6400 | 6.69 秒 | 46 ms | 635 ms | 813 ms |

[UTvTU](https://github.com/XKLMY-hi/UTvTU) 的 C# 程序集已完成[时间轴、音高编辑和音频回传验证](docs/local-worker.md)。图形界面和播放尚未接入。单独执行命令行会重新加载模型。

## 研究方向与许可

下一步优先解决低音元音混淆、颤音的起止与深度，以及缺失参考时的发音稳定性。怒音和假声的少样本生成仍需验证。无固定音高的音源可在早期 [V2 材质模式](docs/unit-modes.md)单独测试。

本仓库公开源代码、测试、示例乐谱、训练配方和实验记录。代码许可证待定。训练材料、模型权重、声库和角色分别管理授权。[来源清单](recipes/svs_sources.json)记录资料出处、处理方式与校验信息。请将本地素材、个人参数和训练产物保存在 [.gitignore](.gitignore) 列出的目录中。

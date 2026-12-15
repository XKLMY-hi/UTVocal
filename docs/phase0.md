# 第一次本地神经音频重建

2026-12-15 · 模型输入为录音，验证编码和重建。实验不接受乐谱，不包含声库身份编码、自动调教或歌声生成。所有录音、试听和权重均在 Git 忽略目录。

## 运行环境

本机已在项目根目录准备好独立的 `.venv`。Python 3.12.10，PyTorch 2.7.1+cu118，GTX 1050 Ti 4 GB。复用了本机已有的 3.12 依赖文件，未修改全局环境。以下命令在仓库根目录的 PowerShell 中运行。已有环境直接跳到测试步骤。

~~~powershell
# 仅在新工作区创建环境。其他设备可换适合自己的 PyTorch 构建。
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip check --python .venv/Scripts/python.exe
~~~

### 不使用外部语料

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py experiments/test_phase0.py
& $py experiments/utvtu_timeline.py
& $py experiments/prepare_phase0.py --out data/synth
& $py experiments/train_codec.py --data data/synth --device cpu --steps 10 --out outputs/smoke
~~~

生成两秒合成测试音，含噪声起音、带限锯齿波和非谐波衰减。仅用于信号测试，不能代表作者制作的无生物声库。

## 录音来源与划分

Sython, [OJaMa-Song: Singing-voice Corpus of an Ordinary Japanese Male](https://sython.org/Corpus/OJaMa-Song/), 2019。作者提供个人研究及分析用途，要求避免再分发，商用需联系作者。本轮仅作本地研究。原始录音、摘录、重建和相应检查点均不进入项目发行包。没有调用远程训练或上传素材。

取官方普通歌唱 take1.zip，下载时 384,237,812 字节，SHA-256 为 `311a4dac59e034eafc4b0be2b81ebec8a50268735ee6018db3ca3f4366661a51`。已核对 ZIP 完整性和 27 条录音，共约 1,433.70 秒。脚本从包内读取 WAV，不解压任意目录。原始为 48 kHz、24 bit，混为单声道，取首个达到峰值帧 RMS 10% 的位置前 100 ms 开始的五秒，逐条统一峰值至 0.66。清单记录原始成员名、采样数、起点和校验值。

| 组别 | 用途 |
| --- | --- |
| 单曲过拟合 | sakurasakura 的 5 秒和合成测试音轮换训练。harugakita 的 5 秒只评估 |
| 多曲实验 | 同一歌手的 25 首歌各 5 秒和合成测试音，轮流抽 1 秒训练。harugakita 用于验证，hato 只在每次实验结束后计分 |

多曲实验的 hato 在后续比较里重复使用，只是留出样例。正式验收需要另外隔离未见角色和新素材。

### 复跑本地实验

把遵循作者要求取得的官方 take1.zip 保存为 `data/raw/ojama-take1.zip`。本机已准备好。输出目录含检查点与试听，复跑时建议使用新目录。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$archive = 'data/raw/ojama-take1.zip'
& $py experiments/prepare_phase0.py --archive $archive --out data/phase0
& $py experiments/prepare_phase0.py --archive $archive --multi --out data/multi
& $py experiments/train_codec.py --device cuda --steps 500 --data data/phase0 --out outputs/phase0
& $py experiments/train_codec.py --device cuda --steps 2600 --data data/multi --out outputs/multi
& $py experiments/train_codec.py --device cuda --steps 2600 --data data/multi --wave-weight 3 --out outputs/wave
& $py experiments/train_codec.py --device cpu --steps 500 --resume outputs/phase0/checkpoint.pt --out outputs/phase0_cpu
& $py experiments/check_audio.py outputs/wave
~~~

`--steps` 指目标总步数。指定相同步数会只加载并评估，调大步数可接续训练。接续时使用同一数据清单和波形损失权重。检查点包含模型、优化器、步数及指标历史。每轮初始种子固定，训练噪声和裁剪按步数确定，不能保证不同设备浮点结果完全一致。

每个输出目录的 `*_ab.wav` 按原音、0.5 秒静音、重建排列，两段使用同一增益防止削波。另有单独的原音、重建 WAV、`metrics.json` 和 `checkpoint.pt`。试听时建议先听训练外片段，再听同曲拟合。

## 原型与完整提案的差异

[训练原型](../experiments/train_codec.py)复用[计时解码器](../experiments/codec_budget.py)的窗函数、激励和卷积块。使用单窗 1024 点复谱，拼入 23 维显式量、粗略自相关音高和有效性标记。编码端每四帧压入 32 维 Z，解码端按四帧展开。128 通道、3 个残差块，725,605 个可训练参数。无独立 G、无 GAN、无流匹配。没有从原音到解码器的频谱直通路径，显式条件仍由原音分析得到。

基础损失为三个窗口的谱收敛误差和对数幅度差，加权叠加波形绝对误差。第三轮训练增加相对波形二范数，评估仍使用相同的基础损失。SNR 按对齐波形的信号和误差能量计算，分贝越高越好，对相位差敏感。清零 Z 对照保持显式条件、周期激励和随机噪声不变。两项指标均不能代替听感测试。

## 本机实测

| 实验 | 步数 | 验证片段基础损失 ↓ | 验证片段 SNR | hato SNR | 训练循环时间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单曲拟合 | 500 | 1.2555 | −2.04 dB | 未测 | 22.0 秒 |
| 多曲基线 | 2,600 | 0.9707 | −2.56 dB | −3.76 dB | 91.4 秒 |
| 多曲加波形误差，权重 3 | 2,600 | 0.6569 | 7.89 dB | 8.57 dB | 93.6 秒 |

初次单曲训练的训练片段为 14.54 dB，换曲后显著下降。后两轮使用相同的多曲清单、裁剪种子、优化器与学习率，仅改变训练目标。最后一轮验证片段清零 Z 后损失从 0.6569 上升到 1.6778，说明该模型使用了潜变量。训练循环计时含阶段性评估和检查点写入，不含环境启动、读入与最终导出。第三轮 PyTorch 峰值已分配显存为 99.27 MiB，不含 CUDA 上下文及其他进程。

四组试听均通过 48 kHz 单声道、样本数、A/B 内容、间隔、峰值与 SNR 复核。推荐先听本机 `outputs/wave/vocal_blind_ab.wav`、`vocal_holdout_ab.wav` 与 `synth_ab.wav`。同歌手、短片段、单种子，无盲听评分。尚未验证跨角色泛化。

**主要缺陷为高频能量不足。** [频段复核](../experiments/check_audio.py)使用 2048 点 Welch 功率谱。4–10 kHz 的重建能量相对原音，验证片段低 5.5 dB，hato 低 3.1 dB，合成测试音低 13.4 dB。下轮先单独对比分带重建损失，同时核查固定频谱缩放和合成片段在训练中的占比。补充另一音源家族和真实无生物发音前，不能推断其角色还原能力。

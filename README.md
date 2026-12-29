# UTVocal

**原生兼容 UTAU 声库的神经歌声合成引擎**　·　Neural singing synthesis for UTAU voicebanks

[3.0 研发复盘](docs/gen3/TR-02.md) · [起音实验](docs/gen3/README.md) · [报告索引](docs/README.md) · [2.1 试听](#listen-21) · [快速开始](#快速开始) · [MIT](LICENSE)

## 3.0 研究进展

**2026-12-29 · 换声验证出现退步，声学架构继续对照**

3.0 希望让用户换一份声库，也能保留已经调好的演唱。最近的试听中，同一段旋律换了几种参考，歌手之间的差别仍然难以听清。机械杂音、发音模糊和鼻音感也没有解决。

我们固定发音和音高，轮换 12 位歌手的异曲参考，按预测谱形与目标的距离排名。**早期原型中，本人参考排第一的有 5 人，最近一个候选只有 1 人。** 这是声学诊断，不能当作听众辨认歌手的正确率。时序自注意力和多尺度卷积在两种评分下互有胜负，现阶段没有依据把全 Transformer 定为唯一方案。

[阅读 TR-02 研发复盘](docs/gen3/TR-02.md) · [查看匿名汇总](docs/gen3/TR-02.json) · [复核计算](docs/gen3/verify_tr02.py)

**3.0 仍处于研究阶段。** 未完成陌生歌手的受控听辨，也未证明整句质量超过 2.1 或精调 UTAU。下方试听来自 2.1，快速开始使用一代代码。3.0 尚无可下载的成品模型。

### 早期原型与起音实验

**2026-12-26 · 本机原型验证**　UTVocal 3.0 把声库导入和演唱规划分开。导入器从录音和原音设定提取音色与咬字特征。演唱专家把乐谱写成可编辑的发音时间、音高和表情曲线。共享声学模型读取这两组条件，生成连续的 48 kHz 歌声。合成时可以换声线，也可以锁住手调音高。

[第一份报告 TR-01](docs/gen3/README.md) 研究辅音能否在音符起点之前发出。在 9 首内部留出作品上，允许独立起音最多提前 180 ms 后，36 处辅音的平均起点绝对误差从 **71.5 ms 降至 36.0 ms**。改善主要发生在起音处。普通发音也多占用了 117 帧休止或特殊标记区，因此仍需保留逐音符关闭的选项。

![起音窗口的六频带平均误差由 16.29 降至 11.32 dB，音内窗口保持 7.87 dB](docs/gen3/figures/onset.svg)

在本机的 5 秒测试片段上，包含演唱规划和波形生成的热启动 P95 为 GPU **0.129 秒**、CPU **0.389 秒**，取两次声库配置中较慢的一组。计时不含首次加载和编辑器。报告还讨论了[换声后如何评估元音](docs/gen3/README.md#4-换声后如何判断元音)和[京剧拖腔的控制实验](docs/gen3/README.md#5-从京剧长音到可编辑的拖腔)。

这 9 首作品随后用于开发回归。原报告与[存档 PDF](docs/gen3/UTVocal-3.0-TR01.pdf) 保留当时的实验条件，不能把这批作品当作后续版本的新盲测。

## UTVocal 2.1

UTVocal 目前支持日语 UTAU 声库。通用歌声模型独立训练，导入新声库时无需针对该声库重新训练或微调模型。

导入时，引擎结合 WAV 录音和原音设定（`oto.ini`）提取音色与咬字特征，保存为音色参数。合成时，演唱专家根据乐谱和歌词生成调教，通用歌声模型结合调教与音色参数生成歌声。完成导入后，渲染无需再读取声库原始录音。

[昇腾训练报告](docs/gen21/README.md) · [二代框架与示例](https://github.com/XKLMY-hi/UTVocal/tree/codex/gen2) · [验证曲线](docs/gen21/ascend.svg) · [原创乐谱](docs/gen21/asakaze.ust)

**单张昇腾 910B2 完成 24,000 步训练。** 本轮更新了 48 kHz 神经波形生成器。2.1 将声库音色、演唱调教和歌声生成分开，换声线时可以沿用同一份调教，改一颗音的音高也能保留原来的声线选择。

<a id="listen-21"></a>

## 试听《朝の風》

[**▶ 01　基础音色**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-plain.wav)　·　[**▶ 02　换音色**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-clear.wav)　·　[**▶ 03　加表情**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-phrase.wav)

[**▶ 04　桃音モモ · Momo Soft**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-momo-soft.wav)　·　[**▶ 05　重音テト · Kasane Teto**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-teto.wav)

> **04、05 仅用于推理试听。** [桃音モモ Soft](https://w.atwiki.jp/momonemomo/pages/39.html) 和 [重音テト](https://kasaneteto.jp/guideline/voice.html) 的 UTAU 声库仅提供音色参考。两套声库的录音和这两段合成音频均不参与 UTVocal 训练。这里只发布成品试听，不公开声库原始录音、音色参数或模型权重。
>
> **Demos 04 and 05 are for inference only.** Neither the UTAU voicebanks nor these renders are used to train UTVocal. Source recordings, timbre parameters and model weights are not distributed.

五版共用同一份原创乐谱和自动音高，每段 16.25 秒，48 kHz / 24 bit WAV，已匹配响度。对比 **01、04、05**，听同一条调教下的咬字和长音。再从第 8 秒对比 **02 和 03**，听同一音色下强弱和唱法的变化。持续元音仍有嗡鸣感，部分辅音偏弱。

克隆后用浏览器打开 `docs/gen21/listen.html`，按 **1–5** 原位切换，点击歌词可跳到对应乐句。

## 2.1 新架构

| 模块 | 如何工作 |
| --- | --- |
| 分层音色参数 | 导入时利用 OTO 提取元音、音区、力度和咬字差异。合成时直接读取编译后的音色参数。 |
| 独立演唱专家 | 从歌词和乐谱预测音高、发音时序与重音，允许预先生成调教、锁定局部曲线。 |
| 共享歌声模型 | 结合音色、调教和表情，预测整句声学轨迹，支持逐音符切换或混合声线。 |
| 48 kHz 波形生成器 | 用连续基频驱动周期激励，分别预测周期声与噪声的滤波响应，输出干声。 |

[训练报告](docs/gen21/README.md)记录了昇腾算子适配、验证方法和本地速度。验证综合误差从 **1.105355** 降至 **0.623862**。已有调教时，五秒乐句热启动合成中位数为 GTX 1050 Ti **0.135 秒**、双线程 CPU **0.744 秒**。

![UTVocal 2.1 在昇腾 910B2 上的验证综合误差全程与后段放大图](docs/gen21/ascend.svg)

> **公开范围**　提供脱敏框架、程序生成输入的训练示例、音频算子自检、汇总曲线和试听。二代训练集与模型权重均未发布。公开示例可验证接口与训练流程，无法直接生成上面的试听。

在 [二代分支](https://github.com/XKLMY-hi/UTVocal/tree/codex/gen2#运行-21-公开示例)运行声学训练示例，或查看[昇腾音频算子自检](https://github.com/XKLMY-hi/UTVocal/blob/codex/gen2/examples/audio_device_check.py)。

---

## 一代模型与命令行

[快速开始](#快速开始) · [一代技术路线](#技术路线) · [首轮结果](#首轮结果) · [本机使用](docs/svs-local.md) · [训练与导出](docs/svs-pretrain.md) · [研发计划](docs/svs-roadmap.md) · [文档索引](docs/README.md)

UTVocal 的目标是保留声库的音色、咬字和质感，让模型从真人演唱中学习怎样起音、连唱、换气和收尾。导入声库后，用户可以先预览 UST 乐谱的自动音高，手动改几个音，再生成 48 kHz 歌声。固定同一份调教还可以直接换声库比较。

**一代为研究原型。** 首轮预训练和独立乐谱评测已完成，可通过 Python 命令行或本地常驻进程运行。[UTvTU](https://github.com/XKLMY-hi/UTvTU) 已完成[无界面联调](docs/local-worker.md)，图形界面和播放尚未接入。

> 以下命令使用一代代码。可以用 CPU 自检整条流程。要运行经过训练的一代模型，请先[训练并导出](docs/svs-pretrain.md)。

## 技术路线

音色和演唱曲线分开保存。`voice.json` 描述声库的音色，可在多首歌中复用。`plan.json` 记录一条乐句的演唱曲线，可交给不同声库演唱。

~~~mermaid
flowchart LR
    B["日语 CV / VCV 声库"] --> V["五元音音色参数"]
    V --> A["乐谱声学网络"]
    S["UST 音符与歌词"] --> T["发音与时序"]
    T --> A
    T --> P["可编辑的演唱曲线"]
    A --> W["神经源滤波合成"]
    P --> W
    E["五条表情曲线"] --> W
    W --> Y["48 kHz 歌声"]
~~~

- **一次导入，多次使用。** 读取声库别名与原音设定，选取稳定元音，按音区汇总为 [5 × 32 个音色参数](utvocal/joint/profile.py)。后续渲染无需打开原录音，也无需调用 UTAU 重采样器。
- **先调教，再合成。** 首轮选用的[演唱模型](utvocal/svs/musicianship.py)根据上下文预测音高和强弱。基频（F0）曲线每 5 ms 一个点。交回完整曲线后，渲染直接采用用户的修改，跳过音高预测。
- **把音高和音色分开控制。** [乐谱网络](utvocal/svs/score_model.py)读取谱面音区、发音上下文和静态音色，预测 50 维声学修正量。手画的音高绕过这个网络，直接控制[波形生成器](utvocal/svs/wave.py)的周期激励。神经网络分别对周期声和噪声滤波，生成单声道波形。

[从八个音符到 240,000 个采样点](docs/svs-architecture.md)以示例乐句为线索，解释音色提取、时序、53 维声学控制、表情和训练方法。

## 快速开始

以下命令在 Windows x64、Python 3.12 和 PowerShell 下验证。使用 GPU 时先安装适合本机的 PyTorch 2.7.1，再安装其余依赖。

~~~powershell
git clone https://github.com/XKLMY-hi/UTVocal.git
Set-Location UTVocal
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

| 命令 | 成功后可以检查什么 |
| --- | --- |
| `rehearse` | `runs/quickstart/check.json`。用[程序生成的信号](recipes/svs_fixture.json)将两个网络各训练 4 步，检查断点续训和独立导出。 |
| `plan` | `outputs/quick/plan.json`。示例曲 [そらにひびくうた](examples/sora.ust) 应有 1,000 个音高点。 |
| `render` | `outputs/quick/demo.wav`。应得到 5 秒、48 kHz 单声道音频。**自检模型只用于验证流程，音质不代表首轮训练结果。** |

安装依赖后，自检可离线运行。命令会拒绝覆盖已有输出，重跑时请更换目录或文件名。完整回归测试使用 `& $py -m unittest discover -s tests -v`。

### 使用自己的声库和已训练模型

将有权使用的日语声库放入 `voicebanks/MyBank/`。第一条命令可单独检查声库。后三条需要在 `models/first/` 放置同一次导出的 `model.json`、`field.json` 和 `networks.pt`。

~~~powershell
& $py -m utvocal scan "voicebanks/MyBank" local/bank.json
& $py -m utvocal joint-profile "voicebanks/MyBank" local/voice.json --field models/first/field.json
& $py -m utvocal.svs plan examples/sora.ust local/plan.json --model models/first --threads 2
& $py -m utvocal.svs render examples/sora.ust local/song.wav --model models/first --profile local/voice.json --pitch local/plan.json --threads 2
~~~

- **换声库**时只换 `--profile`，保留同一模型和 `plan.json`。有音阶后缀时参照[多音阶导入](docs/svs-local.md#导入个人声库)，缺少独立元音的 VCV 声库可尝试[换库试听脚本](docs/svs-results.md#同谱换声库与末步试听)。
- **改音高**时编辑 `plan.json` 的 `cents_from_A4`，给一段曲线加 100 即升一个半音。保持数组长度，修改歌词或音符后重新运行 `plan`。有[演唱模块](docs/svs-selection.md)时可在预览阶段加 `--vibrato-scale 0.25` 减弱颤音。
- **调表情**时在示例的 `render` 命令末尾加 `--expressions examples/sora.expression.json`。[示例曲线](examples/sora.expression.json)包括张力、力度、声带紧张度、性别和气声。张力调节明亮度与冲劲，声带紧张度调节从松弛到挤压的质感。

## 首轮结果

单张 V100 完成乐谱网络 **18,000 步**与波形网络 **120,000 步**训练。15.16 小时训练录音中，能用独立日语乐谱直接监督演唱的只有两位歌手、87 首、36.78 分钟。

[首轮评测](docs/svs-results.md)使用预先[锁定的组合](recipes/svs_first_lock.json)，乐谱 2,000 步、波形 10,000 步。波形验证损失在 83,000 步最低，但换入读谱流程后低音区更容易混淆 /i/ 和 /e/。训练末步、验证最优和主评测是三个不同的版本。

| 验证问题 | 观察到的结果 | 对照范围 |
| --- | --- | --- |
| [能保留个人音色吗](docs/svs-results.md#个人音色能否与指令音高分开) | 使用五元音参考后，平均谱差从 6.811 降至 4.405 dB | 20 位外部歌手，跨曲取参考，测孤立元音。谱差不能换算为听感还原率。 |
| [自动调教改善了什么](docs/svs-results.md#只比较两个版本都测到的音高) | 21 首留出曲的连音误差均下降，平均改善 8.59 音分，95% 区间为 6.52–10.57。音符内部误差增加 3.05 音分 | 使用同一合成器，只替换规则音高。连音统计取 11,910 个共同可测窗，误差截断到 200 音分，先按曲再按歌手平均。 |
| [长音颤动是否过多](docs/svs-results.md#音高与持续音) | 1,871 个可测长音中，真人有 315 个符合周期判据，模型预测 1,863 个 | 另一批 22 位歌手。周期检测只反映特定的音高变化，仍需人工核对唱法。 |

[给原版 UTAU 相同调教](docs/svs-results.md#给原版同一套自动调教)后，音高检出率会明显影响两边的总分。目前还没有盲听证据证明整体听感优于原版。

### 五秒乐句的本地速度

[常驻进程预热后](docs/svs-results.md#本地速度与-utvtu-时间轴)各测量 30 次。合成从已有音高曲线开始，包含完整 48 kHz 音频回传，不含声库导入、宿主混音和写盘。单次命令行还要重新加载模型。

| 设备 | 启动与预热 | 音高预览 P95 | 合成中位数 | 合成 P95 |
| --- | ---: | ---: | ---: | ---: |
| GTX 1050 Ti 4 GB | 8.20 秒 | 26 ms | 126 ms | 133 ms |
| Core i5-6400 | 6.69 秒 | 46 ms | 635 ms | 813 ms |

## 一代后续研究方向

一代的研究计划包括从更多带谱真人演唱中学习连音、颤音取舍和句尾处理，同时从声库中提取更完整的咬字与质感。怒音、假声、同角色声线融合与音符级切换列入[研发计划](docs/svs-roadmap.md)。无固定音高的音源可在独立的 [V2 材质模式](docs/unit-modes.md)中测试。

## 仓库导航与许可

[一代模型](utvocal/svs/) · [示例乐谱与曲线](examples/) · [训练配方](experiments/README.md#从哪份配方开始) · [实验与评测](experiments/README.md#按问题选脚本) · [回归测试](tests/) · [全部研究文档](docs/README.md)

UTVocal 的原创代码和随附技术文档采用 [MIT 许可证](LICENSE)。试听音频、乐谱、声库、角色、音色参数、训练材料及模型权重不在这项授权内。第三方材料遵循各自的使用条款。[一代来源清单](recipes/svs_sources.json)记录了当时的资料出处与处理方式。请将本地素材、训练产物及个人音色参数保留在 [.gitignore](.gitignore) 列出的目录中。

## 致谢

- 感谢 [@DHGMM](https://github.com/DHGMM) 提供 codexPro100 账号支持。


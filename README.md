# UTVocal

UTVocal 是一个面向 UTAU 声库的神经歌声合成引擎项目。目标是让用户在导入声库后完成一次预处理，在编辑器里预览和修改自动音高，再按乐句快速合成歌声。首选宿主为 [UTvTU](https://github.com/XKLMY-hi/UTvTU)。

## 当前进度

首轮 48 kHz 歌声模型可以从日语 UST 自动预测起音、连音、跳进、强弱与持续音，用声库导入时提取的静态元音参数合成整句。这条路径在渲染时不读取声库 WAV，不调用原版 UTAU。

波形网络已训练 120,000 步，乐谱网络已训练 18,000 步。试听默认采用[预先锁定的权重](recipes/svs_first_lock.json)，分别取第 10,000 和 2,000 步。波形频谱验证最优在第 83,000 步，但直接替换后会加重低音区的 /i/ 与 /e/ 混淆。

- [首轮演唱结果](docs/svs-results.md)包括 21 首留出乐谱、原版 UTAU 接收相同调教的对照、22 位外部歌手和三个声库的数值检查。现阶段最稳定的进步是连音，长音容易颤得过多，声库缺一整列元音时也容易唱错。
- [本机使用](docs/svs-local.md)说明如何导入音色、预览自动调教、调低颤音、编辑音高与表情，以及生成 WAV。仓库不含推理权重、录音或个人声库参数。
- [选型依据](docs/svs-selection.md)记录网络结构、分阶段训练和消融。[训练说明](docs/svs-pretrain.md)列出 15.16 小时训练数据的来源和复现步骤，其中能直接监督日语读谱的有 36.78 分钟。

首轮模型已在 UTvTU 的 C# 程序集上验证音高编辑与音频回传，编辑器界面和播放尚未接入。常驻进程预热后，生成并回传 5 秒、48 kHz 音频的 P95 为 GTX 1050 Ti 约 133 ms、i5-6400 约 813 ms。首次启动和预热需约 7 至 8 秒。

## 此前的本地实验

此前本地的 [48 kHz V2 编解码器](docs/pretrain-results.md)训练至 96,000 步，验证集选中 94,000 步。该步数只属于旧编解码器。旧模型有两条可复核的路径。

- **按声库已有采样合成**。日语 CV、VCV 和[零散 WAV](docs/loose.md)可提取声学控制、相位与神经残差，按谱面编辑时长、音高和[五条表情曲线](docs/v2-expression.md)。无固定音高的音效另有材质模式。
- **根据乐谱生成**。从[少量元音及多音阶参考](docs/register-profile.md)保存本地音色参数，从[谱面预测声学轨迹](docs/score-acoustic.md)，再[生成神经残差和高频周期成分](docs/code-generation.md)。合成时不需要对应音节的录音。两条路径都可[预计算和手动修改音高](docs/tuning-pilot.md)。

用 [UTAU 原版](docs/original-utau.md)和 [UTvTU 的 Worldline](docs/worldline.md)做过数值对照。缺失元音、跨音区身份、假声与怒音、编辑器内加载仍在研究。现有结果不能证明人耳判断的音质或演唱表现超越原版。早期 V1 说明见[乐谱合成](docs/phrase.md)、[音高与增益编辑](docs/pitch-control.md)、[声库工具和基础模型](docs/foundation.md)及[本地环境与首轮实验](docs/phase0.md)。

首轮验证以日语 CV、VCV、零散采样和已有发音设计的无生物音源为主。GPU 档的目标是预处理和音高预测完成后，两秒内生成完整的五秒乐句。CPU 档保留本地离线合成能力。

已通过本地 UTvTU 的 C# 程序集[往返验证音高与音频](docs/local-worker.md)。旧版 V2 常驻进程预热后，5 秒乐句包含 48 kHz 音频回传的 P95 为 GTX 1050 Ti 约 105 ms、i5-6400 约 595 ms。首次启动及预热另需约 6 至 8 秒。首轮歌声模型另行计时。尚未接入编辑器界面和播放。

## 运行现有实验

当前研发以[数值验证与回归对照](docs/numeric-validation.md)为主。固定模型和素材，按发音、音阶、移调和时长分组。该流程只输出 JSON 指标，无需试听。

[V2 首轮试验](docs/v2-pilot.md)记录了从 V1 到可编辑周期激励与神经残差的变化。判断音高与音色的关系时，同时检查[编码中能否读出音高](docs/v2-conditioning.md)、[固定目标音高时更换来源的影响](docs/v2-transfer.md)和[升八度的元音误差](docs/v2-high-vowels.md)。

在安装了 NumPy、SciPy、SoundFile 和 PyTorch 的 Python 环境中，从仓库根目录执行以下命令。这些测试使用合成数据，无需下载声库或权重。

~~~powershell
python -m unittest discover -s tests -v
python experiments/utvtu_timeline.py
python experiments/test_phase0.py
python experiments/codec_budget.py --device cpu --threads 4 --runs 30
~~~

- [离线测试](tests)覆盖 UST 时间轴、CV/VCV 选样、特征缓存、手改音高、编解码、数据集隔离和训练断点续跑。
- [日语起音与韵腹预测](docs/articulation.md)从谱面导出两组参考时间。[两位歌手的联合时序](docs/joint-timing.md)修正异常的 /p/ 时长，并在 101 份外部演唱上复核合成结果。
- [22 人独立研究评估](docs/kodoku.md)分开检查谱面与实唱的调性差异、自动音高、时序及跨歌曲的音色校准。
- [纯乐谱生成](docs/score-acoustic.md)从日语谱面预测声学轨迹，可导入[孤立元音](docs/bank-transfer.md)补全没有录制的 CV。默认只对韵腹做个人音色校正。
- 可选的[个人辅音参数](docs/onset-memory.md)让句首或休止后的起音参考其他元音的 CV。隐藏整列录音后起音谱差降低，但连唱分类命中也降低，默认关闭。
- [两位歌手的同谱复核](docs/parallel-songs.md)分别检查自动音高、时序和短参考校准的迁移效果。
- [日语联合语料](docs/joint-data.md)、[跨音区的元音谱模型](docs/tract.md)和[联合声学模型](docs/joint-acoustics.md)用独立歌曲验证参考对合成的影响。[二阶段训练](docs/refinement.md)比较预测时序与额外歌手约束。

- [连唱的个人音色](docs/connected-singing.md)在 21 位外部歌手上比较五段参考和更多参考。见[联合模型的导入、预推理与完整计时](docs/joint-render.md)及[高音区稀疏谐波对照](docs/partial-omission.md)。

- [真实声库的 495 个 CV](docs/joint-bank.md)揭示了缺元音失败的原因之一。可在导入时[选择频谱校准](docs/spectral-calibration.md)，并按乐句使用[日语连音音高预测](docs/joint-pitch.md)。
- 只有 CV 也能[从韵腹创建音色](docs/nucleus-support.md)。独立元音和 CV 分开估算后取平均，在隐藏整组辅音的原调测试中，元音命中从 456 提升到 478/495。实唱和高音仍存在退步。
- [日语辅音诊断](docs/initials.md)比较原录音、原版 UTAU、神经重合成和只给元音的谱面生成。分类器换到真实声库后有明显偏差。
- [同一配音者的声库和两段实唱](docs/paired-voice.md)验证全局与局部音色参数，并逐个替换元音做反查。另见[21 位歌手的完整波形](docs/held-audio.md)和[按孤立元音估计起音](docs/relative-pitch.md)。
- [同一转写、同一音高下与原版 UTAU 比较](docs/paired-original.md)，在这位配音者的实唱中，神经重合成与纯生成的平均元音谱差较小，[短时变化](docs/paired-motion.md)仍弱于原版。
- [独立进程复算和同谱试听](docs/score-isolation.md)核实三条乐谱生成路径只读参数与模型。可另行加载有采样的两条对照路径。
- [录音包络的短时补偿](docs/motion-recovery.md)在解码时可用 `render --recover-motion` 选用。对同一录音的变化方向有改善，对另一次演唱的变化方向没有显示出改善。
- [纯乐谱生成的元音内动态](docs/variation.md)从训练歌中估计不同元音的短时变化。在 21 首测试歌曲上，变化分布更接近实唱，单次生成的变化方向仍难预测。
- [限制元音内的缓慢漂移](docs/short-variation.md)减少了随机种子对元音中心的影响，另在 101 份整曲复算。
- [多音阶个人谱形](docs/register-response.md)检查同一声库随音符变化的音色。部分歌手的高音更准，低音会退步，暂未设为默认。
- 当起音和韵腹在同层分别存在时，可选择[按原有采样补全缺少的 CV 组合](docs/cv-completion.md)，包括带发音标注的无音高材质。
- [同库乐音与敲击](docs/unit-modes.md)可分别指定合成方式，手绘音高只影响乐音。
- [试验唱法曲线与完整计时](docs/techniques.md)支持强声、气声谱形和粗糙纹理。另见[真实发声、紧张度与低频保护测试](docs/voice-quality.md)。
- [同音高的真人发声对照](docs/phonation.md)检查张力和声带紧张度各自改变什么，以及只靠两个谐波判断挤压感的局限。
- [从真人强弱唱学习力度造成的谱形改变](docs/effort.md)在五位测试歌手上降低了目标谱差。对日语声库表情层的改善很小，需选用 `--effort-model`。
- [时间轴测试](experiments/utvtu_timeline.py)检查变速、前导时间、音高单位和 48 kHz 到 44.1 kHz 的转换。测试独立运行，不启动 UTvTU。
- [编解码测试](experiments/test_phase0.py)检查声学分析、神经网络梯度、数据完整性和重复评估。
- [解码器计时](experiments/codec_budget.py)使用随机权重。具备研究检查点与声库后，可用[整句评测](experiments/check_phrase.py)测量预处理后的乐谱渲染时间。

扫描本地声库无需模型权重。将下方目录改为自己的声库路径，输出文件须位于声库之外且尚未存在。

~~~powershell
python -m utvocal scan "voicebanks/MyBank" outputs/bank.json
python -m utvocal loose "voicebanks/MyClips" outputs/clips.json --japanese
python -m utvocal --help
~~~

已有 V2 权重和音高预测器时，以下命令只生成曲线及数值报告。替换声库和权重路径。示例乐谱需要对应的日语发音。没有预测器时去掉两条命令中的 `--tuner` 及其值，回到规则曲线。CPU 运行可用 `--device cpu`。

~~~powershell
$bank = "voicebanks/MyBank"
$codec = "outputs/v2/pilot22_200x64/best.pt"
$tuner = "outputs/pitch/nit2/tuner.json"
python -m utvocal plan $bank examples/sora.ust outputs/preview.json --tuner $tuner
python experiments/check_phrase.py $bank --metrics-only --checkpoint $codec --expected-pitch outputs/preview.json --tuner $tuner --expressions examples/sora.expression.json --retune-upper --device cuda --out outputs/preview-check
~~~

预处理耗时和预热后的整句合成耗时分开报告。以 `--pitch` 显式传入手绘曲线时，渲染不会再次叠加自动调教。命令行导出 WAV 及整体峰值保护见[表情曲线用法](docs/v2-expression.md)。

## 设计文档

| 主题 | 文档 |
| --- | --- |
| 产品范围与验收 | [需求](docs/requirements.md) · [研发路线](docs/roadmap.md) |
| 声库与角色身份 | [音色表示](docs/timbre-architecture.md) · [编码器训练与解耦](docs/timbre-training.md) · [五名未见歌手的缺元音与唱法对照](docs/singer-prior.md) |
| 歌声生成 | [混合声学表示](docs/acoustic-representation.md) · [神经音频编解码器](docs/neural-codec.md) |
| 编辑器与数据 | [UTvTU 接入及素材候选](docs/utvtu-integration.md) |
| 训练与复核 | [素材来源与划分](docs/v2-corpus.md) · [潜变量容量](docs/v2-latent.md) · [声学条件与缺失代码](docs/v2-conditioning.md) · [24,000 步规模试验](docs/v2-scale.md) |
| 首轮歌声预训练 | [两阶段训练](docs/svs-pretrain.md) · [模型选型](docs/svs-selection.md) · [独立评测](docs/svs-results.md) · [本机使用](docs/svs-local.md) |
| V2 编解码器预训练 | [数据重建、训练和恢复](docs/pretrain.md) · [FP32 配方](recipes/pretrain.json) · [复核程序](experiments/review_pretrain.py) |
| 联合声学训练 | [带谱日语语料](docs/joint-data.md) · [多歌手模型](docs/joint-acoustics.md) · [时序与元音训练](docs/refinement.md) · [整曲复核](docs/held-audio.md) |
| 声库预处理 | [个人音色参数](docs/tract.md) · [参考校准](docs/spectral-calibration.md) · [音高过渡](docs/joint-pitch.md) · [个人音高建议](docs/relative-pitch.md) |
| 乐句生成 | [从乐谱合成](docs/joint-render.md) · [升八度损失定位](docs/pitch-gallery.md) · [能量修正](docs/score-energy.md) · [常驻进程和 UTvTU 联调](docs/local-worker.md) |
| 移调与带宽 | [音高检测](docs/periodicity.md) · [带宽校正](docs/v2-bandwidth.md) · [高次谐波](docs/v2-upper-pitch.md) · [混合噪声](docs/v2-noise.md) |
| 身份和元音验证 | [V1 误差定位](docs/decoupling.md) · [包络插值](docs/v2-envelope.md) · [跨音区与缺元音](docs/v2-transfer.md) · [真实高音](docs/v2-high-vowels.md) |
| 独立对照 | [录音设备与音色](docs/recording-channel.md) · [外部基频标注](docs/periodicity.md) · [未录制的日语 CV](docs/bank-transfer.md) |

## 数据与许可

项目计划开源，具体许可证待定。代码、模型权重和第三方声库分别管理授权。建议将本地素材放入 `data/` 或 `voicebanks/`，将训练产物放入 `checkpoints/` 或 `outputs/`。这些目录已列入 Git 忽略规则。

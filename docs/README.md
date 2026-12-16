# UTVocal 研究文档

[返回项目首页](../README.md) · [快速开始](../README.md#快速开始) · [示例乐谱](../examples/sora.ust) · [实验程序](../experiments)

第一次接触项目，可以先读[首轮评测](svs-results.md)了解自动调教在哪些地方有效，再按[预训练说明](svs-pretrain.md)检查本地环境。已有独立导出模型时，从[本机使用](svs-local.md)开始。

当前合成路径在 [`utvocal/svs/`](../utvocal/svs)。早期的 V1、V2 与联合声学实验保留各自的模型、素材要求和计时口径。V2 的 96,000 步与首轮歌声模型的 120,000 步属于两次独立训练。各文档中的数据目录、训练断点和试听路径均指本地文件。

## 当前歌声模型

- [首轮模型的本机使用](svs-local.md)
- [首轮预训练与独立乐谱评测](svs-results.md)
- [首轮预训练的选型依据](svs-selection.md)
- [首次歌声联合预训练](svs-pretrain.md)

## 需求、架构与编辑器

- [歌声合成引擎需求与原型验收](requirements.md)
- [技术决策与首版验证路线](roadmap.md)
- [音色表示架构提案](timbre-architecture.md)
- [音色编码器训练与解耦实验](timbre-training.md)
- [混合声学表示](acoustic-representation.md)
- [条件神经音频编解码器](neural-codec.md)
- [本地验证与 UTvTU 接入](utvtu-integration.md)
- [编辑器常驻渲染与真实 UTvTU 时间轴](local-worker.md)

## 声库导入与音色补全

- [从零散 WAV 到可编辑的乐句](loose.md)
- [同一声库里的乐音与敲击](unit-modes.md)
- [只用孤立元音，补全未录的 CV](bank-transfer.md)
- [补全声库里缺少的 CV 组合](cv-completion.md)
- [联合模型用实际 UTAU 声库生成缺失音节](joint-bank.md)
- [从不同音高的少数元音估计音色](tract.md)
- [用多音阶声库预测没录过的音区](register-profile.md)
- [多音阶参考是否需要一条个人音区曲线](register-response.md)
- [只用导入的元音校准谱形](spectral-calibration.md)
- [用其他 CV 的韵腹补充独立元音](nucleus-support.md)
- [从其他元音的 CV 估计个人辅音](onset-memory.md)
- [跨歌手的元音补全与唱法提示](singer-prior.md)

## 从谱面到演唱

- [日语音符的起音和元音时序预测](articulation.md)
- [乐谱到音高建议的首轮数值验证](tuning-pilot.md)
- [日语乐谱生成声学轨迹](score-acoustic.md)
- [日语多歌手声学实验的素材和分组](joint-data.md)
- [分开预测辅音时长和韵腹位置](joint-timing.md)
- [两位日语歌手的连音音高预测](joint-pitch.md)
- [两位日语歌手的联合声学预测](joint-acoustics.md)
- [预测时序和陌生歌手约束](refinement.md)
- [从声库预处理到五秒乐句](joint-render.md)
- [给个性化振荡器限制能量修正](score-energy.md)
- [用孤立元音提供个人音高建议](relative-pitch.md)
- [连音末尾的换气](breath.md)

## 表情、唱法与持续音

- [五条表情曲线与乐谱的绑定](v2-expression.md)
- [唱法曲线和整句测量](techniques.md)
- [真实发声与表情代理指标](voice-quality.md)
- [同元音、同音高的紧张度与张力检查](phonation.md)
- [从强弱唱对照学习力度曲线的谱形](effort.md)
- [保留录音里已有的元音变化](motion-recovery.md)
- [纯乐谱生成的元音内动态](variation.md)
- [限制元音内缓慢的随机漂移](short-variation.md)
- [为整段歌曲生成短时动态](whole-variation.md)

## 真人歌声与 UTAU 对照

- [少量参考如何保留连唱中的个人音色](connected-singing.md)
- [单独检验辅音起音](initials.md)
- [同一配音者的 UTAU 和两段实唱](paired-voice.md)
- [同一批日语乐谱，换一位演唱者](parallel-songs.md)
- [另一首歌里的声音能不能保留到 48 kHz 波形](held-audio.md)
- [22 位外部歌手的日语验证](kodoku.md)
- [原版 UTAU 和两条神经合成路径对照同一人的实唱](paired-original.md)
- [元音内的短时变化损失在哪里](paired-motion.md)
- [乐谱直接生成与原音引用的核对](score-isolation.md)
- [和原版 UTAU 同音对照](original-utau.md)
- [与 UTvTU 现有重采样器的数值对照](worldline.md)

## 音高与元音可分性

- [元音与谐波包络的误差来源](v2-envelope.md)
- [高音时，音高正确但元音仍会混淆](v2-high-vowels.md)
- [角色音色、元音和音高能分开到什么程度](v2-transfer.md)
- [强高次谐波导致的采样音高偏差](periodicity.md)
- [移八度时先检查测量范围](pitch-range.md)
- [升八度后，元音损失发生在哪一步](pitch-gallery.md)
- [单独改变可测谐波，能解释多少元音混淆](partial-omission.md)
- [换录音设备，音色和音高会怎么变](recording-channel.md)

## V2 编解码器与本地预训练

- [48 kHz 编解码器的第一轮多源试训](v2-pilot.md)
- [V2 编解码预训练数据与隔离](v2-corpus.md)
- [神经残差的容量和原音高](v2-latent.md)
- [编码条件、残差容量与可预测性](v2-conditioning.md)
- [48 kHz 编解码器的本地规模试验](v2-scale.md)
- [在一张显卡上预训练 48 kHz 可编辑编解码器](pretrain.md)
- [48 kHz 首轮本地预训练与验证](pretrain-results.md)
- [没有原唱时，如何生成 48 kHz 残差](code-generation.md)
- [48 kHz 输出的最高频带](v2-bandwidth.md)
- [高频也需要跟随乐谱移调](v2-upper-pitch.md)
- [原旋律泄漏与带噪采样](v2-noise.md)

## 早期原型与验证方法

- [从 UTAU 采样到独立解码](foundation.md)
- [第一次本地神经音频重建](phase0.md)
- [Pilot V1 数值验证](numeric-validation.md)
- [从 UTAU 声库与 UST 合成一条乐句](phrase.md)
- [可编辑的谐波解码分支](pitch-control.md)
- [Pilot V1 的元音可分性与音高解耦](decoupling.md)

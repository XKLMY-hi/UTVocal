# UTVocal 实验入口

[项目首页](../README.md) · [模型架构](../docs/svs-architecture.md) · [研究文档索引](../docs/README.md) · [首轮结果与复算命令](../docs/svs-results.md#复算主要统计)

从仓库根目录运行脚本。只想将 UST 合成为歌声时，请用 [`utvocal.svs` 命令行](../docs/svs-local.md)。这里的程序用于训练、选型和测量，涉及真实声音的实验需要自备相应授权材料和模型。

## 从哪份配方开始

| 目的 | 文件与入口 |
| --- | --- |
| 无声库、无权重检查流程 | [微型配方](../recipes/svs_fixture.json)配合[首页 CPU 自检](../README.md#快速开始)，每个网络训练 4 步 |
| 检查目标机器能否运行完整尺寸网络 | [短训配方](../recipes/svs_rehearsal.json)配合[单卡试跑](../docs/svs-pretrain.md#单卡试跑)，每个网络训练 12 步 |
| 复现首轮训练 | 核对[来源和分区](../recipes/svs_sources.json)，用 [prepare_svs.py](prepare_svs.py) 处理材料，再按[正式配方](../recipes/svs_pretrain.json)分别训练波形和乐谱网络 |
| 核对主评测版本 | [模型选择记录](../recipes/svs_first_lock.json)包含配置和校验信息，具体组件见[冻结与复核](../docs/svs-selection.md#冻结与复核) |

迁移到另一台机器时，[bundle_pretrain.py](bundle_pretrain.py) 可按固定文件清单从 Git 创建并核验代码包。数据、个人参数和训练断点不在代码包中。早期 [V2 配方](../recipes/pretrain.json) 属于[独立的编解码实验](../docs/pretrain.md)。

## 按问题选脚本

| 问题 | 入口 | 测量边界 |
| --- | --- | --- |
| 只看乐谱，能预测什么演唱动作？ | [音高曲线](svs_singing.py) · [连音与颤音](svs_gestures.py) · [换气与强弱](svs_phrasing.py) | 检查演唱建议，分开看音符内部和边界 |
| 合成音频能否实现这些动作？ | [整曲渲染](svs_score_audio.py) · [逐曲比较](compare_svs_songs.py) · [强弱](svs_dynamics.py) · [辅音](svs_diction.py) | 直接在波形上测量，包含生成器和测量器的影响 |
| 音高误差降低是否因为更容易检测？ | [检出率分解](svs_detection.py) · [共同可测窗](svs_common_pitch.py) | 后者固定神经合成器，只换调教，比较两版都能测到的窗 |
| 给原版相同的曲线会怎样？ | [同调教比较](svs_exchange.py) · [本地对照试听](svs_listen.py) | 原版对照需要本地 UTAU 工具，神经渲染本身不依赖它们 |
| 换声库还像原来的人吗？ | [同谱换库](svs_bank_preview.py) · [跨曲交换](svs_transfer.py) · [声库分组](svs_banks.py) | 检查静态参考与合成谱形，身份相似度仍需听评 |
| 移调会不会唱错元音？ | [音区与训练步数交叉](svs_register_replay.py) · [整曲元音](svs_song_vowels.py) · [元音边界](svs_vowel_edges.py) | 分开测量指令音高、谱面音区和发音类别 |
| 怎样定位波形还原和控制问题？ | [波形消融](compare_svs_wave.py) · [录音细节](svs_wave_detail.py) · [五条表情](svs_controls.py) | 给定真实控制的还原能力和自主读谱能力要分别验证 |

## 演唱模块在哪里训练

[演唱上下文](fit_performer.py)、[音节强弱](fit_accent.py)、[辅音](fit_diction.py)、[持续音动态](fit_nuance.py)和[波形响应校正](fit_response.py)分别拟合。选用了哪些组件、各自用哪一步权重，见[首轮选型依据](../docs/svs-selection.md)。

运行结果请写入本地 `outputs/` 或 `runs/`。复算时保留所用的数据划分、模型校验值和评测条件。更多历史实验可以从[按主题整理的文档](../docs/README.md#按主题查阅实验记录)反查对应程序。

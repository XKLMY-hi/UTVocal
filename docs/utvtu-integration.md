# UTVocal 本地验证与 UTvTU 接入

2026-12-15 · 基于本地 UTvTU-NEXT 的 codex/frontend-next 分支，提交 7abaf22a。对照[产品目标](requirements.md)和[研发路线](roadmap.md)。本文保留初始接入计划。后续[常驻进程和无界面联调](local-worker.md)已经在真实的 UTvTU 程序集上验证音高与音频往返，宿主项目保持不变。

## 1. 产品与工程边界

- 优先支持 Windows 上的 UTvTU。独立引擎管理声库预处理、预推理、乐句合成和模型版本。UTvTU 保留编辑、调教、撤销、保存、播放和导出职责。暂缓单独开发另一套编辑器。
- 建议原创代码采用 [MIT](https://opensource.org/license/mit)，与本地 UTvTU 的 LICENSE.txt 一致。MIT 允许商业使用，也允许他人在保留所需声明的情况下商用代码。具体授权仍待项目方确定，本轮未写入正式许可证或公开发布。
- 训练素材、基础权重、推理代码和个人声库分别记录来源与许可。建立研究用和可发布训练用两份清单，权重记录训练清单版本。私人声库与训练缓存默认留在本机。商业化可围绕独立授权的音色包、优化服务或托管算力开展。

## 2. 本地宿主核对

本地目录与 utvocal 同级。以下路径均相对于 UTvTU-NEXT。后续在 UTvTU 动手前须按其 AGENTS.md 和 HANDOVER.md 复核实际目录、分支与变更。

| 源码位置 | 已有行为 | 适配建议 |
| --- | --- | --- |
| OpenUtau.Core/Render/Renderers.cs | Classic 歌手有可选渲染器列表和 CreateRenderer 工厂 | 增加可选 UTVOCAL 渲染器及工厂分支，保留原默认项。检查渲染器选择列表和工程往返，不影响传统渲染 |
| OpenUtau.Core/Render/IRenderer.cs | Layout、Render、取消令牌、预渲染标记、音高与实际曲线读取接口 | C# 适配器返回单声道样本、起点、前导和时长。预推理独立缓存，不能假定预渲染调用只要求音高 |
| OpenUtau.Core/Render/RenderPhrase.cs | 已有 notes、phones、timeAxis、曲线、前导、音高和偏移前音高。pitchInterval = 5 tick | 同时保留原始音素别名与上下文。模型音素不可直接拿 VCV 别名替代。按宿主时间轴重采样 |
| OpenUtau.Core/Editing/NoteBatchEdits.cs | LoadRenderedPitch 按相对 tick、MIDI 半音及 voiced 写入，支持基准音高偏移和覆盖路径 | 默认先显示建议，用户采纳后通过编辑命令提交。应用范围排除手动锁定与无效帧。自动预览层和锁定保护仍需实现 |
| OpenUtau.Core/Render/RenderPhrase.cs、Renderers.cs | DYN 转成线性增益，ApplyDynamics 处理输出动态 | 保留宿主 DYN 音量语义。另设演唱力度及紧张度，避免力度和音量重复应用。张力、气声、性别先校准曲线范围与方向 |
| OpenUtau/Program.cs、OpenUtau.Core/SignalChain/AudioSettings.cs、OpenUtau.Core/DiffSinger/DiffSingerRenderer.cs | 启动配置 44,100 Hz 双通道，已有渲染器把不同采样率转换到 44,100 Hz | 引擎保留 48 kHz 单声道。交给宿主前一次性转换至 AudioSettings.SampleRate。宿主负责声道与混音。原生 48 kHz 验收使用引擎的独立输出 |

### 时间和音高约定

- 每四分音符 480 tick。音高网格从 phrase.position − phrase.leading 开始，每 5 tick 一点。模型网格按 5 ms 帧距、2.5 ms 首帧中心取样。用 timeAxis 做双向映射，跨变速点分段插值。
- 渲染采用最终 pitches，单位为 MIDI 半音 × 100。减去 6900 得相对 A4 的音分。模型预测回写时，以 69 加相对音分除以 100 得 MIDI 半音，ticks 相对乐句起点。清音或无效区间以 voiced=false 标记。休止、清辅音、周期激励和曲线可编辑性分别判断。
- 自动预测从未叠加手动偏移的条件产生，缓存须区分自动建议与最终合成曲线。不能把已加 PITD 的完整曲线再次当预测偏移相加。
- 先按绝对时间计算宿主片段边界，再求样本数。保留先行发声，补偿重采样延迟。复测负 tick、变速、延音、短休止、接缝及整曲累计误差。

[独立检查脚本](../experiments/utvtu_timeline.py)可用 `python experiments/utvtu_timeline.py` 复测。首轮 3 项通过，覆盖 100 ms 前导、120 转 80 BPM、C4/A4/C5 音高单位往返、240,000 到 220,500 个采样及 2 秒标记位置。这里只模拟单位换算。真实 C# 时间轴和编辑曲线另由[联调程序](../experiments/editor_probe.py)复核。

### 接入顺序

1. 在引擎内固定乐句请求和返回值。预处理按素材指纹与模型版本缓存，音高预推理返回时间、目标音分和有效性，整句合成返回音频与位置。每次请求携带工程修订号、种子和取消信号。
2. 首次联调可用常驻本机推理进程，避免每句重载模型。先回传测试信号检查时长、取消和缓存，再换训练模型。预览或导出失败时明确提示，允许用户切回现有渲染器。
3. 先用 Classic 歌手完成渲染器切换。没有 oto.ini 的散采需要单独的导入路径或生成只读映射，需验证宿主能否构造有效 phones。无生物别名只表明音符可触发该样本，需另核实实际发音内容。
4. 后续评估把实数神经网络导出到宿主可用的运行时，复数频谱、激励与重叠相加可留在独立信号处理模块。以相同输入对比 Python 原型与部署结果。

## 3. 第一批素材候选

下表所列素材仍为候选。PJS 官方下载在首轮验证时遇到配额限制，现用 [OJaMa-Song](phase0.md) 单独做本地研究。项目没有现成的同角色配对数据。分别记录原始 WAV、训练、衍生权重公开、商用和示例音频的条件。

| 候选 | 适合的验证 | 使用边界 |
| --- | --- | --- |
| [PJS v1.1](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) | 48 kHz、100 首日语短歌，配 MIDI、MusicXML、音素标签。先做编解码重建、音高干预和对齐 | 官网列 CC BY-SA 4.0。保留归属和许可记录，分发衍生成果前单独核对适用义务。它不提供另一声库的同角色真值 |
| [つくよみちゃん](https://tyc.rei-yumesaki.net/material/utau/how-to-use/) | 四音阶 VCV 加四种表情。验证别名、子库、缺音区和表情切换 | [官方条款](https://tyc.rei-yumesaki.net/material/utau/terms/)区分研发与可还原该声线的模型发布，后者有署名和使用条件。先作为本地导入及评测候选 |
| [夏目悠李](https://ksdcm1ng.wixsite.com/njksofficial) | 同一角色页面列有歌声数据库与 UTAU 资源，优先核查是否同演唱者、同角色设定、独立录制 | [使用条款](https://ksdcm1ng.wixsite.com/njksofficial/%E8%A6%8F%E7%B4%84-rules)包含报告、授权、再分发和衍生成果限制。未确认可作公开基础权重或商用训练数据 |
| [アンネ・マティコート](https://utao.jimdofree.com/無生物音源/アンネ-マティコート/) | 四种火柴相关声音，支持单音别名。用于瞬态、噪声材质和后缀测试，不能据此证明缺音补全 | [project UTAO! 规则](https://utao.jimdofree.com/read-me-利用規約/無生物音源-利用規約/)提及 AI 学习、署名、原始素材再分发和法人用途。企业使用需咨询 |
| [Vivi](https://utao.jimdofree.com/無生物音源/vivi/) | 振荡打击乐，假名对应不同敲击方式，验证无可靠基频和长尾 | 同一项目规则。不能用作完整日语歌词测评 |

还缺真实日语 CV 和有明确辅音、元音设计的无生物声库，以及同一角色的普通与怒音配对。先用程序构造可控的锯齿波元音和噪声辅音测试，再补作者声库。不同来源不得拼成虚假的同一角色训练对。

## 4. 本地与远程算力

本机 i5-6400、GTX 1050 Ti 4 GB。保留原 Python 3.14 CPU 环境，另用 Python 3.12 和 PyTorch 2.7.1+cu118 建立独立环境。已在其中验证 CUDA 卷积、FFT、反向传播、短片段训练和 CPU 检查点加载。

优先在 GPU 档测完整 5 秒乐句能否在 2 秒内完成，另报编辑到试听的延时。CPU 档验证可离线完成、可取消、不冻结界面、内存可控，先报告实测再定等待阈值。开发机不自动成为最低推荐配置。

能在小数据上重建、稳定断点恢复且明确数据可用范围后，再按实测吞吐和训练规模估算远程成本。租用和上传单独决定，不将个人声库默认带上云。

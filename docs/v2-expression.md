# 五条表情曲线与乐谱的绑定

[表情层](../utvocal/expression.py)接在 V2 乐句渲染器上。导入阶段仍可缓存整套声库特征。曲线能和[自动调教](tuning-pilot.md)、手绘绝对音高、[高次谐波移调](v2-upper-pitch.md)一起使用。五个声学操作的作用可单独验证，尚无同人多唱法标注支持生理或听感结论。

[日语真实发声核对](voice-quality.md)发现自然 TenseV 与当前紧张度正端的 H1−H2 方向有冲突。五个旋钮目前只承诺下表的信号变化，尚无听感或生理含义的验收。

## 使用方式

~~~powershell
python -m utvocal expressions examples/sora.ust outputs/my-expression.json
python -m utvocal render data/tyc examples/sora.ust outputs/phrase.wav --checkpoint outputs/v2/pilot22_200x64/best.pt --tuner outputs/pitch/nit2/tuner.json --expressions examples/sora.expression.json --retune-upper --peak-dbfs -1 --device cuda
~~~

模板可用文本编辑器修改。第二条演示如何加载[样例曲线](../examples/sora.expression.json)。`score_sha256` 对歌词、音名、采样时钟下的起止和总长度做校验。改了歌词、时值或谱面音高后需要重建或重新对齐。更换同一乐谱的自动或手绘音高曲线无需重建。

- 每个轴可给全局常数，或给至少两个严格按时间递增的 `[毫秒, 数值]`。范围 −1 到 +1。时间从谱面零点计算，若有提前辅音可以从实际预留范围内的负时间开始。
- 每 5 ms 取帧中心做线性插值，再对齐各音符。区间外、空数组和未写的轴为未提供，数值为 0。显式写 0 时保留已提供标记。全中性路径与未传曲线逐采样一致。原始音高和缓存不会被修改。
- `material` 模式只支持力度。曲线不会把无基频素材强制转换为有调人声。现阶段输入为单独 JSON，未映射各宿主的自定义 Flags。

| 控制 | 对声音的操作 |
| --- | --- |
| 张力 `tension` | 从第三谐波起，1.3–3.6 kHz 渐入高频增益，稳态最大 ±3.5 dB，在元音锚点额外 ±2 dB。另叠加短时 ±1.25 dB 起音 |
| 力度 `effort` | 全段 ±5 dB，元音锚点额外 ±3 dB。锚点两侧高斯时间尺度分别为 26 和 55 ms |
| 声带紧张度 `pressure` | 守恒前两次谐波总功率，正值降低第一谐波相对第二谐波的电平，改变 H1−H2 约 ∓5 dB。挤压感需要后续听感校验 |
| 性别 `gender` | 固定谐波间距，把共鸣包络移动 ±156 音分。正值上移。此处的参数名沿用编辑器习惯 |
| 气声 `breath` | 通过有声强度平方控制。负端衰减高频残差，启用高次谐波移调时保护估计的周期比例。正端叠加由元音包络整形的气流噪声，最大增益系数 0.12。随机序列由全局种子和音符起点确定 |

## 验证

[实验](../experiments/expression_probe.py)使用 [つくよみちゃんUTAU音源](v2-corpus.md)既有的 k/s/n/m 开发面板，8 层 × 4 组辅音 × 5 个元音。冻结 `pilot22_200x64` 第 8,000 步，GPU 开启高次谐波移调。每条取中性、五轴单独两端、张力和紧张度的四角，共 2,400 个组合。所有曲线保持原音高数组、输出长度和两端休止区精确不变。以下均为波形上独立测量的中位差。

| 从 −1 调至 +1 | 主效应 | 固定原录音模板的元音命中，负端 / 正端，共 160 |
| --- | --- | ---: |
| 不施加表情 | 基准 | 147 / 147 |
| 张力 | 2.3–5 kHz 相对 120–1,200 Hz +6.68 dB，起音相对中部 +2.05 dB | 144 / 146 |
| 力度 | 中部 +10.23 dB，起音相对中部 +4.92 dB | 147 / 147 |
| 声带紧张度 | H1−H2 降低 10.00 dB | 149 / 152 |
| 性别 | 另用五种滤波器 × 五个 F0，反算共鸣移动 −152.5 / 0 / +155 音分，25/25 严格递增 | 143 / 146 |
| 气声 | 0.8–5.8 kHz 非谐波网格功率占比 +23.89 dB | 147 / 150 |

张力 × 紧张度的四角干预中，张力对 H1−H2 的影响绝对值 P95 为 0.008 dB，紧张度对明亮度的影响 P95 为 0.003 dB。只检验了两个代理指标，性别轴仍会改变 H1−H2。气声两侧作用的频带不同，负端到中性并非在同一指标上稳定单调。全部条件各有 4,241 个测音窗，命中 ±50 音分的有 4,238 或 4,239 个，未检测到八度错误。

首版较平坦的加噪包络和 0.18 增益使气声正端只剩 62/160 个元音命中，明亮度随之上升 6.83 dB。改为按完整对数包络整形后，明亮度变化降至 0.26 dB。张力高频调节从 ±6 dB 收窄并改起音，负端与正端分别从 130、139 提升到 144、146。这些调整使用了开发面板，不能当作独立测试。

力度最大时 13/160 个峰值超过 1，最大 1.743。默认研究导出保留浮点峰值。`render`、`decode` 和 `reconstruct` 可用 `--peak-dbfs -1` 在必要时统一衰减整段，保留相对强弱，不放大安静片段。这个上限针对离散采样点，不保证重构模拟峰值。所有训练和误差报告都使用衰减前波形。

## 五秒完整乐句

使用[样例 UST](../examples/sora.ust)、五条曲线、提前算好的 1,000 帧神经音高和高次谐波移调。每设备预热五次再取三十次，含全部音符和最终 240,000 个采样点回到主机内存。两种设备上音符内部 314/314 个测音窗均在 ±50 音分。末音加 100 音分，之前的音符逐样本不变。

| 本机设备 | 首次准备 s | 自动音高 P95 ms | 整句 P50 / P95 / 最大 ms | 末音实测差 |
| --- | ---: | ---: | ---: | ---: |
| GTX 1050 Ti | 5.31 | 6.27 | 159.9 / 174.5 / 180.7 | +99.83 音分 |
| i5-6400 四线程 | 3.84 | 7.31 | 281.8 / 512.2 / 663.8 | +100.23 音分 |

自动音高在 CPU 上独立计时。首次准备受操作系统文件缓存影响。计时不含文件导出、宿主界面或缺音生成。渲染时已缓存采样的神经残差，各设备的伪随机噪声可不同。

~~~powershell
$ckpt = "outputs/v2/pilot22_200x64/best.pt"
python experiments/expression_probe.py --checkpoint $ckpt --retune-upper --vowels outputs/v2/anchor/ksnm.json --device cuda --out outputs/check/express.json
python experiments/check_phrase.py data/tyc --checkpoint $ckpt --metrics-only --retune-upper --expressions examples/sora.expression.json --tuner outputs/pitch/nit2/tuner.json --expected-pitch outputs/pitch/nit2/sora.json --device cuda --runs 30 --out outputs/check/expr-cuda
~~~

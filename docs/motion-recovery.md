# 保留录音里已有的元音变化

[实唱对照](paired-motion.md)里，真人经过编解码器之后，元音内的快变化量从 1.356 降到 0.859 dB。[滤波器](../utvocal/joint/deblur.py)只尝试恢复输入中本来存在的变化。对于从未录制过的句子，仍需单独研究如何生成动态。

## 补偿方式

- 在 48 kHz 下，每 5 ms 一帧的振幅线性插到采样点。按 2,048 样本 Hann 窗对相邻帧的三角插值基函数积分，得到对称的 11 点平滑核 H。真实的振荡、相位、取对数过程不满足线性假设，这是局部近似。
- 仅对去均值的 32 点包络 x 做一次补偿，使用 x 加上 g 倍的 x − Hx。每帧补偿在所有谱点的最大差值不超过指定上限。邻域最弱周期强度从 0.8 至 0.98 线性淡入，低于门限或静音不生效。保持频带能量、音量、基频、相位和神经残差。滤波不读录音音高或手绘曲线，真正的振荡器仍由最终 F0 驱动。
- 在[录音重合成路径](../utvocal/joint/recovery.py)，时长变换后再做补偿。保留原有的特征缓存。在 UST 命令里用 `render --recover-motion` 开启。仅适用于 V2.1、auto 和标准谐波频率网格。默认关闭。

## 在真人显式控制上选参

[选择实验](../experiments/recover_motion.py)使用[联合语料](joint-data.md)中的独立歌曲分区，每个合格元音取中心前后共 240 ms，上下文供残差与 48 kHz 波形合成。输入取自真实录音的显式控制，神经残差使用 Flow8 和预测上部谐波，不使用实测相位或实测神经残差。这一步检验解码器，不代表纯乐谱生成。NIT 歌手曾进入基础编解码器。

选择值为逐帧去增益谱差、半倍 10 ms 变化向量的绝对误差和半倍逐元音平均变化量的绝对误差之和，先按歌曲再按歌手等权，单位 dB。仅在 664 个 NIT 与 413 个 PJS 验证元音上筛选。原样 1.6262，g 为 0.5、1、2 并限幅 4 dB 时分别为 1.5997、1.5874、1.5855。g 为 2 限幅 8 dB 时 1.5879，g 为 1 限幅 2 dB 时 1.5961。固定 g 为 2 和 4 dB 上限后打开以下测试集。

| 测试歌手 | 变化方向余弦 ↑ | 变化向量误差 dB ↓ | 逐帧谱差 dB ↓ | 变化量误差 dB ↓ | 五选一 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NIT，6 首 | 0.540 → 0.596 | 0.595 → 0.586 | 1.260 → 1.237 | 0.124 → 0.156 | 627 → 627/703 |
| PJS，15 首 | 0.570 → 0.617 | 0.684 → 0.649 | 1.204 → 1.174 | 0.172 → 0.141 | 301 → 302/351 |

两位歌手的 21 首歌分别检查，变化方向余弦都提高，逐帧谱差和变化向量误差都降低。但 NIT 的平均变化量从 0.794 提到 0.886 dB，超过真人 0.796，导致该组变化量误差增加。每个元音一个 50 ms 中心窗，原调 ±50 音分内两种方法均为 1,047/1,054。降八度均为 965，升八度均为 1,043，其中 7 个 NIT 八度误判出现在只搜索 80–1,200 Hz 的原检测器上。[扩大范围复核](pitch-range.md)时两个估计器在这 7 个窗口都命中目标。升八度仍然用原调实唱作模板，五选一合计 775 → 775，两位歌手的变动各为正负 1。

## 对真实 UTAU 和独立实唱复核

[跨材料复核](../experiments/paired_recovery.py)使用[同一配音者](paired-original.md)的两个表演，共 152 个元音。つくよみちゃんUTAU音源（CV.夢前黎），实唱来自 IrunaBara 的研究语料。夢前黎免费提供研发用声音素材。模型输出均为合成声音。仅在本机做数值实验，未用于模型训练。

| 路径 | 变化量 dB | 变化量误差 dB ↓ | 方向余弦 ↑ | 变化向量误差 dB ↓ | 均值谱差 dB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 实唱原调往返 | 0.859 → 0.969 | 0.501 → 0.398 | 0.654 → 0.704 | 0.995 → 0.911 | 1.379 → 1.381 |
| 声库单元重合成 | 0.684 → 0.747 | 0.750 → 0.696 | 0.012 → 0.012 | 1.593 → 1.624 | 6.614 → 6.617 |

真人原调往返能追踪同一次真实演唱的细节。声库单元与实唱是两次不同的发声，方向相关性仍极弱，逐帧变化向量误差反而上升。声库路径各有 135/152 个跨表演元音命中、152/152 个稳定音高窗命中。这里的证据支持保留原始轨迹的部分细节，不能据此断言另一段发声更自然。

## 录音乐句实际开销

[同一八音符乐句](../experiments/unit_recovery.py)在两份原声库上分别运行。固定 5 秒、240,000 个样本，已准备的单元共用缓存，按交替顺序各 30 次，只计返回内存波形。不同于[常驻进程](local-worker.md)的纯谱面生成及管道传输计时。

| 设备 | 声库 | 原样 P95 ms | 开启 P95 ms | 手绘编辑响应 ±50 音分 |
| --- | --- | ---: | ---: | ---: |
| GTX 1050 Ti | Chiaki CV | 212 | 233 | 92/92 |
| GTX 1050 Ti | TYC VCV | 191 | 226 | 92/92 |
| i5-6400 | Chiaki CV | 277 | 294 | 92/92 |
| i5-6400 | TYC VCV | 342 | 322 | 92/92 |

两种设备、开关两种设置、平直、自动、编辑三条曲线下，CV 的音高窗均为 372/372，VCV 均为 314/314。CPU 的时间波动不作为提速证据。

## 复算

使用[联合时序](joint-timing.md)、[短时变化](paired-motion.md)和[原版 UTAU](original-utau.md)中的路径，`$dec` 包括编解码器、神经残差和上部谐波模型。实验仅写统计报告。

~~~powershell
$motion = "outputs/motion"
$base = @("--checkpoint","outputs/v2/continued/best.pt")
python experiments/recover_motion.py --data data/joint-A @dec --device cuda --out "$motion/recover-A-valid.json"
python experiments/recover_motion.py --data data/joint-A @dec --device cuda --split test --valid "$motion/recover-A-valid.json" --out "$motion/recover-A-test.json"
python experiments/paired_recovery.py --tyc data/tyc --archive data/raw/tyc-study/unofficial.zip --prior "$dir/motion-A.json" --original "$dir/original-A.json" @base --valid "$motion/recover-A-valid.json" --device cpu --out "$motion/paired-A.json"
foreach ($device in "cpu","cuda") {
    python experiments/unit_recovery.py @banks --score examples/sora.ust --tuner outputs/pitch/nit2/tuner.json @base --prior outputs/v2/continued/original-song.json --device $device --runs 30 --out "$motion/unit-$device-A.json"
}
~~~

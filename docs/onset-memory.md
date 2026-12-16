# 从其他元音的 CV 估计个人辅音

[声库音色](spectral-calibration.md)此前只对韵腹做了专门校正。现在可以在声库导入时额外生成一份私有的[辅音参数](../utvocal/joint/onsets.py)，用于一个连唱段的第一个辅音。导入后不需要打开声库。仅在指定 `--onset-profile` 时启用，当前不建议自动开启。

## 如何导入

- [读取器](../utvocal/joint/onset_import.py)按日语假名查一个明确指定的音阶，先找以 `- ` 开头的独立音节，再找单音。也能使用[散采索引](loose.md)和映射后的假名。歧义别名须由用户消解。指纹相同却被分配到多条候选的录音全部跳过。不把无音高材质送入有声辅音估计。
- 依据先行发声取前后各 240 ms，过短的开头补零。需要先行部分为 15 至 220 ms，之后至少有 100 ms，韵腹 20 至 80 ms 内电平和周期强度足够。把先行部分等比例变换到 24 个位置。每处为相对电平、周期强度、去均值包络、相对频带能量、平坦度，共 50 个数。每个确切辅音按可用的不同元音取逐点中位数。「し」不会合到 /s/，「ち」「つ」也不共用 /t/。
- 参数中有辅音及其覆盖元音，没有 WAV、原始录音位置、别名路径、F0 轨迹、绝对时长或神经残差。仍然含声音特征，不能当作匿名数据。八层实验中的普通 G4 单独导入，27 个辅音来自 111 个 CV，JSON 约 600 KiB。Chiaki 为 27 个辅音、107 个 CV。导入时不同声线和不同音阶不要混合。
- 复核发现 Chiaki 的「を」与独立「お」文件指纹相同，原先的 108 个 CV 里有一个重复来源。现在[检查独立元音的来源](../utvocal/joint/cv_source.py)，排除该项，不再给 /w/ 提供 /o/ 证据。下方 11 行测试不含 /w/。TYC 完整与缺 /u/ 的两份辅音参数重新生成后逐字节不变。
- 合成时以乐谱预测的起音和韵腹时刻为准，在辅音内插值，与生成模型的轨迹混合。相对电平用当前预测元音作基准，在到达韵腹前约 15 ms 逐渐撤去影响。重新约束频带功率和清浊，所有周期激励都用已确认的音高曲线。变化范围外只有相邻一帧的确定性频带能量增量会重新计算。波形仍受解码器上下文和相位累积影响。
- 只影响句首或休止后有足够空间的辅音。缺少该辅音、短到不足三帧、缺乏可用韵腹或相邻音符未休止时退回共享声学模型。单音录制时没有前一个元音，这份参数不应用于内部连音。强度为零完全绕过，有参数而未给强度时取 0.8，属于实验设置。

## 隐藏全部同列 CV

[实测](../experiments/onset_memory.py)沿用[495 个 CV 面板](initials.md)，つくよみちゃんUTAU音源（CV.夢前黎）八层和 Vocal: Chiaki（千亞紀 CHiAKi）一层。逐层每次隐藏 11 个同元音 CV，只用该层其他四列 44 份录音提取辅音。11 个目标的 WAV 均不参与这次导入。每层另用五个独立元音给所有条件提供相同的韵腹参数。因而这是缺少 **CV 组合** 及其全部同列辅音的测试，目标元音本身仍有参考。

使用[联合时序 clockB](joint-timing.md)、mean100、Flow8、上部谐波和功率限制。逐个重现旧控制量的 11 行分类结果。只依据共享模型的时钟合成整段。450/495 个目标有同辅音的独立证据，另 45 个用了共享预测，仍计入评分。完整导入允许更多拗音或外来音，不能直接等同于这个 55 音子集。

[检索](initials.md)以同声库、同音阶、同元音的 11 份真实录音作候选，比较起音九个频带相对功率。正查用合成找录音，反查用录音找合成。另列连唱分类器的 11 行命中和与原录音的分类判定相同的数量。所有计数分母 495，原调 48 kHz 波形。

| 辅音来源与强度 | 起音谱差 dB ↓ | 正查 | 反查 | 连唱分类 | 判定与录音一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 共享模型 | 5.622 | 84 | 155 | 267 | 119 |
| 仅校正电平 0.8 | 4.975 | 97 | 160 | 248 | 159 |
| 只改包络、频带与平坦度 0.8 | 5.509 | 141 | 137 | 192 | 209 |
| 同声库 0.4 | 4.510 | 137 | 210 | 254 | 200 |
| 同声库 0.8 | 3.888 | 164 | 221 | 211 | 208 |
| 换声库 0.8 | 5.106 | 154 | 150 | 166 | 171 |
| 同声库错配辅音 0.8 | 5.925 | 71 | 59 | 98 | 129 |

- 同声库 0.8 在 450 个有证据的音中，428 个谱差小于共享预测，397 个小于换声库。换库时只换辅音，保留本人的元音、调教和乐谱。TYC 各层用 Chiaki 作为对照，反向用 TYC 的 G4。九层各自的起音谱差均下降，普通四层 5.427 → 3.668 dB，表情四层 5.407 → 3.663 dB，独立 CV 声库 7.262 → 5.667 dB。九层只代表两位配音者。
- 连唱分类器的 267 → 211 是明确退步。相同分类器对原录音仅 190 个正确，改后和原录音的判定相同次数增加，但错误的判定也可能一致。正反查也只命中约三至四成，g 行正查仍为零。当前证据支持有参考时更接近相应的起音谱形，不能证明咬字清晰或音质提高。
- 对同一音高预览分别叠加 −1,200、0、+1,200 音分。相对原调录音的起音谱差，降八度从 5.598 降至 3.900 dB，升八度从 6.188 降至 4.383 dB。这是对原录音的相似度，未用真实移调重唱作目标。三档的每个方案均有 3,960/3,960 个稳定元音音高窗在 ±50 音分内，未测全部辅音的 F0。元音五选一分别由 454、456、378 变为 454、456、379。原调的逐条命中也完全一致。

## 工具和复算

下列变量来自[声库对照](joint-bank.md)、[联合时序](joint-timing.md)、[宿主](local-worker.md)和[音高设置](relative-pitch.md)。`$heads` 是两份声库参数，按 `$voices` 对应的先后顺序加载。对单独的 `score-render` 只指定一份。传入的手绘曲线须以同一时序事先生成。

~~~powershell
python -m utvocal onset-profile data/tyc "$folder/heads-tyc.json" --suffix _G4
python -m utvocal onset-profile data/tyc "$folder/heads-partial.json" --suffix _G4 --vowels aieo
python -m utvocal onset-profile data/eval-chiaki/ChiakiCV_tandoku "$folder/heads-cv.json"
python -m utvocal score-plan examples/sora.ust "$folder/preview-mem.json" @newTime --intonation outputs/pitch/jointA/pooled.json --pitch-profile "$folder/perf-tyc.json" --pitch-detail both
python -m utvocal score-render examples/sora.ust "$folder/result-mem.json" @newTime @revised @dec @models @curves --anchor mean100 --device cpu --profile "$folder/known.json" --pitch "$folder/preview-mem.json" --bound-energy --onset-profile "$folder/heads-tyc.json"
$heads = @("--onset-profile","$folder/heads-tyc.json","--onset-profile","$folder/heads-partial.json","--onset-strength","0.8")
foreach ($device in "cuda","cpu") {
    python experiments/worker_probe.py @newTime @revised @dec @voices @models @curves @style @heads --device $device --runs 30 --out "$folder/worker-$device-mem.json"
    python experiments/editor_probe.py @newTime @revised @dec @voices @models @style @heads --device $device --host "$hostDir" --out "$folder/host-$device-mem.json"
}
python experiments/onset_memory.py @banks @newTime @revised @dec @probe --atlas outputs/joint/atlasA.json --previous "$dir/score-B.json" --reference "$dir/reference-A.json" --device cuda --audio --out "$dir/memory-A.json"
~~~

整句计时包括传回 PCM，每种设备 30 次。预热后 5 秒乐句的 48 kHz P95 为 GTX 1050 Ti 110 ms、i5-6400 534 ms。启动与预热分别约 7.1 和 5.6 秒。独立 UTvTU 程序集测试的末音升 100 音分，55/55 窗在预期的 ±5 音分内，两个设备都通过了宿主采样率和位置核验。

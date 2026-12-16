# 唱法曲线和整句测量

[三条试验曲线](../examples/sora.techniques.json)与[五条基础表情](v2-expression.md)分开保存。两种渲染都支持，默认全部关闭。基础表情的气声主要改变气流噪声，breathy 取同元音、同音区下气声唱法和普通唱法的谱包络差。控制含义有交集，叠加时仍须验证音色。

| 名称 | 当前实现 | 范围和限制 |
| --- | --- | --- |
| belt | [VocalSet 训练组](singer-prior.md)强声与普通唱法的群体谱形差 | 0 到 1 |
| breathy | 同上，用气声唱法与普通唱法的差 | 0 到 1，与 belt 逐帧相加不得超过 1 |
| rough | [成对极端发声](voice-quality.md)学习的局部谱形，低频衰减保护旋律 | 0 到 1，对应 0 到 0.55 的混合幅度 |

曲线随乐谱指纹绑定，输入为整句常数或至少两个按时间递增的 `[毫秒, 强度]` 点，区间外为零。时间相对谱面零点。空列表和省略表示未给值。5 ms 帧中心线性插值。三条曲线只对能解析为日语 CV 或 VCV 的谱面生效，遇到无法识别的歌词会报错。声库子库后缀由选样环节处理。单独拨音「ん」不应用唱法，材质模式不支持人声曲线。

[推理](../utvocal/techniques.py)在声库路径按 OTO 先行发声点进入，纯乐谱路径按预测韵腹进入。两者均有短渐变。强声和气声唱法只插值书面 MIDI 音区的共享谱形差，加到已有的声学控制上，随周期强度衰减。手写 F0 不会重复决定音区。rough 在生成波形后按周期强度平方门控，加上固定随机序列。没有用极端录音的相位或原音高做参考。此处不包含个体化技巧预测、真实假声或完整怒音模型。

## 复现

先按[声学模型](score-acoustic.md)、[声库校正](bank-transfer.md)、[唱法先验](singer-prior.md)和[粗糙纹理](voice-quality.md)准备本地文件。若只启用某一类曲线，可省略另一类权重。下列命令只输出数值。首次要编辑其他乐谱时，用 techniques 命令生成对应的空白模板。

~~~powershell
python -m utvocal techniques examples/sora.ust outputs/check/blank.json
$fx = @("--techniques","examples/sora.techniques.json","--singer-prior","outputs/study/chosen/singer.pt","--rough-model","outputs/rough/dev/local_shelf.json")
$codec = "outputs/v2/pilot23_200x64/best.pt"
$tuner = "outputs/pitch/nit2/tuner.json"
$models = @("--frame","outputs/performance/frameA/acoustic.pt","--temporal","outputs/performance/temporalA/acoustic.pt","--timing","outputs/performance/attackV2/timing.json","--tuner",$tuner)
$shared = @("--checkpoint",$codec,"--expressions","examples/sora.expression.json","--device","cpu")
python -m utvocal profile data/tyc outputs/check/profile.json @models --suffix _G4 --vowels aiue
python -m utvocal score-render examples/sora.ust outputs/check/score.json @models @shared @fx --profile outputs/check/profile.json
python experiments/score_benchmark.py @models @shared @fx --profile outputs/check/profile.json --runs 30 --threads 4 --out outputs/check/full-cpu.json
python experiments/check_phrase.py data/tyc @shared @fx --metrics-only --tuner $tuner --retune-upper --runs 30 --out outputs/check/lookup-cpu
~~~

[整句计时](../experiments/score_benchmark.py)在同一进程把权重、声库画像、技法、表情、预先预测的音高放在内存中。每次重新构建时序、音素和音高输入，执行两个声学网络、音色校正、声源与残差、全部曲线、设备同步和主机内存拷贝。不复用合成好的波形。冷启动和预调教单列，不包括宿主界面、进程通信、重采样或音频设备播放。重复结果按样本精确比较。最后一个音符再手动升 100 音分，报告可测窗、实测中位变化和首个改变的样本。

纯乐谱路径统计每个书面音符两端各去 25 或 80 ms 后的全部窗。选样路径以实际选中的音素区间为界，可能因下一音的辅音提前结束。两种命中的分母不同。没有可靠 F0 的窗仍计入分母。

## 日语开发面板

[数值实验](../experiments/technique_probe.py)固定 [つくよみちゃんUTAU音源](v2-corpus.md) 的 8 层 × k/s/n/m × 5 元音。使用 V2.1 八千步和高次谐波移调。先用精确别名锁定 WAV 和区间，核对指纹、OTO 和时间轴，交给唱法模块的是同一别名已确认的日语假名。每层真实的五个独立元音作固定模板。第一轮保留完整群体谱差。每项只改变唱法，比较重测元音与相对中性版本的声学变化中位数。

| 条件 | 元音 /160 | ±50 音分 /4,241 | H1−H2 dB | 亮度 dB | 非谐波占比 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中性 | 148 | 4,239 | 0 | 0 | 0 |
| belt 0.5 | 145 | 4,238 | −2.31 | +2.19 | −1.97 |
| belt 1 | 127 | 4,238 | −4.63 | +5.52 | −3.54 |
| breathy 0.5 | 136 | 4,239 | +1.23 | −1.57 | +0.85 |
| breathy 1 | 105 | 4,239 | +2.47 | −3.07 | +1.57 |
| rough 0.5 | 143 | 4,238 | 0.00 | +0.19 | +14.64 |
| rough 1 | 127 | 4,238 | 0.00 | +0.69 | +20.26 |
| belt 1 加 rough 1 | 90 | 4,238 | −4.48 | +6.32 | +18.76 |
| breathy 0.5 加 rough 0.5 | 141 | 4,239 | +1.25 | −1.16 | +15.14 |

所有输出保持原始曲线、长度和两端静音，不出现八度错，样本峰值低于 1。强声最大时 /u/ 从 28 降至 16 个，气声谱形最大时 /a/ 从 30 降至 10 个，粗糙最大时 /o/ 从 30 降至 13 个。原调准确率不足以说明唱法保留了发音。固定模板对整体亮度也很敏感，分类损失不能直接换算成听不清的字数。

~~~powershell
python experiments/technique_probe.py --vowels outputs/v2/anchor/ksnm.json --checkpoint $codec --singer-prior outputs/study/chosen/singer.pt --rough-model outputs/rough/dev/local_shelf.json --out outputs/check/tech-panel.json
~~~

### 到底丢失了什么

[同唱法诊断](../experiments/technique_probe.py)改用同一层另外三行辅音各自生成的韵腹平均向量作为参照，查询的辅音行不参与模板计算。两列始终用同一组录音，仅改变模板是否也应用所查询的唱法。另给出同唱法时，最近错误类距离减正确类距离的中位差，越大表示容易分开。

| 查找条件 | 中性模板 /160 | 同唱法模板 /160 | 同唱法间隔 dB |
| --- | ---: | ---: | ---: |
| 中性 | 154 | 154 | 4.50 |
| 强声 0.5 / 1 | 146 / 121 | 155 / 157 | 5.41 / 6.02 |
| 气声谱形 0.5 / 1 | 148 / 108 | 156 / 157 | 4.52 / 3.98 |
| 粗糙 0.5 / 1 | 148 / 129 | 155 / 154 | 3.98 / 3.26 |
| 强声 1 加粗糙 1 | 87 | 157 | 4.93 |

模板不匹配解释了相当一部分损失。粗糙满值时，虽然同唱法仍有 154 个命中，类间隔缩小约 28%。另外，唱法差本身使用了歌词元音，如果它代替了录音里的发音，匹配模板的结果会偏高。

[错配实验](../experiments/technique_conflicts.py)把每个韵腹的谱差依次换成其他四个元音的谱差。原波形、目标音高、歌词、时长、正确标签都不变。模板固定使用其他三个辅音行、**正确元音的唱法**，相同发音的四次干预相关。

| 条件 | 音色差用对时 /160 | 错配后仍命中原发音 /640 | 转向错误提示 /640 |
| --- | ---: | ---: | ---: |
| 强声 0.5 | 155 | 597 | 13 |
| 强声 1 | 157 | 559 | 24 |
| 气声谱形 0.5 | 156 | 603 | 11 |
| 气声谱形 1 | 157 | 594 | 17 |

错配有影响，强声比气声更明显。即使给出错误的谱差，多数样本保留了原录音的发音线索。上述实验只检验发音，不验证歌手身份是否保持。低频保护纹理也有取舍。粗糙 1 若换用固定谱差 `offset_shelf`，独立元音模板从 127 升至 151，同唱法间隔从 3.26 升至 4.55 dB。但与满值强声同开时，八度错从 0 增至 8。保留两种可选权重，不自动切换。

[谱差对照](../experiments/technique_shifts.py)将变化方向投影到五个普通元音差向量的正交补空间。强声的独立元音命中由 127 升至 147，但亮度变化从 +5.52 降至 +0.10 dB。用两个验证歌手、同人同元音且实测 F0 差 ≤50 音分的真实普通与强声元音配对，测谱形 MAE 相比不加唱法的改善也从 0.943 降至 0.044 dB。因此不采用这种投影。半强度改善 0.821 dB，气声谱形半强度改善 0.512 dB，均保留为手动控制。原型优先从中等强度开始。

~~~powershell
$panel = @("--vowels","outputs/v2/anchor/ksnm.json","--checkpoint",$codec,"--singer-prior","outputs/study/chosen/singer.pt")
python experiments/technique_shifts.py @panel --data outputs/study/dev.json --out outputs/check/shifts.json
python experiments/technique_conflicts.py @panel --out outputs/check/conflict.json
python experiments/technique_probe.py @panel --rough-model outputs/rough/dev/offset_shelf.json --out outputs/check/offset.json
~~~

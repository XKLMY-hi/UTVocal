# 乐谱直接生成与原音引用的核对

固定曲目为 [そらにひびくうた](../examples/sora.ust)，8 个音符，首尾各有 250 ms 休止。48 kHz 单声道，5 秒共 240,000 个采样点。三个版本依次使用逐音直音、自动调教、自动调教及表情和唱法。后一版改变[五条表情](v2-expression.md)、[唱法](techniques.md)与[力度响应](effort.md)。全部使用相同的 48 kHz 编解码器、联合声学模型、流匹配残差和高频预测器。

个人信息来自免费公开的 [つくよみちゃんUTAU音源（CV.夢前黎）](https://tyc.rei-yumesaki.net/material/utau/)。这里的声音都是合成声音，仅供本机研发试听。录音、可还原特征、试听音频及含声音的页面都留在本地。参见[音源使用说明](https://tyc.rei-yumesaki.net/material/utau/terms/)。

## 原录音参与了哪个环节

- 导入时从 G4 的五个独立元音得到 5 × 32 项个人谱差，另用其他 CV 估计 27 组[短时辅音统计](onset-memory.md)，每组为 24 帧、50 项。它们包含音色与起音信息，不能当成无个人信息的文件。起音参数只影响句首或休止后满足条件的辅音。此次只有「そ」使用。
- [音高风格](relative-pitch.md)从五个元音估计开头约 −31 音分的相对趋势，此库该档未找到可用的稳定长音颤音。1000 帧音高从谱面预测后可以编辑。
- 渲染读入谱面、权重、表情与参数。基频驱动周期激励，声学网络和残差网络给出声音的其余部分。没有选取对应录音，没有以真实录音的潜变量代替生成，也没有调用原版重采样器。声音中仍有确定性的信号处理。
- 另做两条有采样的路径。原版 UTAU 调用 resampler 与 wavtool，44.1 kHz 输出统一转至 48 kHz。神经重合成读取对应 VCV 的录音及分析特征。两者都接收同一份自动音高，发音对齐方式可能不同。

## 隔离复算

[父进程](../experiments/score_isolation.py)在临时空目录仅放入 Python 源码、UST、明确列举的 JSON 和权重，先检查源文件指纹。新解释器以隔离模式重新预测音高并渲染。运行时[子进程](../experiments/isolated_child.py)禁止 Python 层调用读音频、声库扫描、选样、单元重合成、重新编码、重采样、外部进程和网络接口。退出后父进程才打开对照 WAV。它能检查这次调用路径，不是操作系统沙箱，也不证明训练数据没有记忆。

2026-12-16 本机 CPU 实验中，自动音高预览完全相同，三个 float32 PCM 各 240,000 点，按位差异均为 0。关闭个人辅音、保留五元音和音高后，有 221,649 点的位表示不同。起音处的微小改变会改变后续相位，差异点数不能理解成个人辅音覆盖的时长。未做音质偏好结论。

## 复算与试听

从仓库根运行。固定实验路径清单见 [FILES](../experiments/score_isolation.py)，需要预先生成本地模型和参数。输出要用新目录。未指定原版工具时只生成四条纯谱面路径。原版工具与声库要同时传入，原版分支另做程序校验。

~~~powershell
python experiments/listen_sora.py --out outputs/listen/score-only
python experiments/listen_sora.py --tyc data/tyc --engine D:/UTAU/resampler.exe --wavtool D:/UTAU/wavtool.exe --out outputs/listen/sora-local
python experiments/score_isolation.py --listen outputs/listen/sora-local --out outputs/listen/recheck.json
~~~

- `sora-ABC.wav` 中直音、自动、表情从 0、5.6、11.2 秒开始，保留各自原始响度。
- `same-pitch.wav` 的顺序为原版 UTAU、使用原音的神经重合成、纯乐谱生成。三者按整句 RMS 对齐。
- 在本机打开 `sora.html` 可以同步切换和循环。音轨为嵌入的 16 位 PCM，全部匹配整句 RMS，个别段落和人耳响度仍可能不同。数字键按页面标号切换，切换用 12 ms 交叉淡化。页面只在按下播放后启动本地音频。它包含音频内容，不打包、不上传。

要在两份个人声库之间对照，用同一份未加 `--pitch-profile` 的预览、相同起音强度和相同的谱形校准方法。只替换 `--profile` 与 `--onset-profile`。这一对照同时改变两个来源，进一步区分二者时可去掉个人辅音。

# 可编辑的谐波解码分支

2026-12-15 · 研究原型。复用[基础模型 light](foundation.md)的检查点和特征包，附加一个 161,448 参数的幅度预测网络。固定录音对应的 A、Z 和时长，按用户曲线改变有声段 F0。此阶段还需原录音的编码结果，无法从歌词和音符生成新发音。

## 使用

在已准备[本地研究环境](phase0.md)的仓库根目录运行。研究权重、语料、可恢复录音的特征和试听文件均不随代码分发。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$base = 'outputs/foundation/light/checkpoint.pt'
$head = 'outputs/harmonics/v1/paired/head.pt'
& $py -m utvocal encode data/multi/vocal_blind.wav outputs/source.npz --checkpoint $base
& $py -m utvocal decode outputs/source.npz outputs/up.wav --checkpoint $base --pitch-head $head --shift-cents 200 --gain-db -3
~~~

- `--curve pitch.json` 可替代 `--shift-cents`，`--gain-curve gain.json` 可替代 `--gain-db`。两种文件都是一维数值数组。每 5 ms 一帧，长度为 48 kHz 采样点数除以 240 向上取整。五秒对应 1,000 个值。帧中心在 2.5、7.5、12.5 ms 等位置。内部补帧使用末值。
- 音高为相对原始轨迹的音分偏移。接口接受 ±1,200 音分，训练干预范围限于 ±400 音分，超出部分未验证。输出增益范围 −120 到 +24 dB，在波形上应用，不能代替演唱力度。正增益可能令浮点 WAV 峰值超过 1。
- 不指定 `--pitch-head` 时保留原有解码路径，可用于非谐波声源。该路径拒绝非零音高修改。指定后，即使偏移为零，也会重新合成有声段。父检查点的 SHA-256 必须与训练时匹配。
- Python 可调用 `LocalCodec(base, device, pitch_head=head).decode(packet, shift_cents=delta, gain_db=gain)`。路径用 pathlib.Path，曲线按上述规则传入。调用不会改写原特征。

## 旧模型为何不响应音高编辑

在五秒 harugakita 和 hato 上固定输入与噪声，分别去掉单一路径。比较时关闭输出静音门，按完整重建可测的全部帧统计。与先前仅看输入有声帧的统计范围略有区别。

| 干预 | harugakita 电平变化 | hato 电平变化 | 仍在原重建音高 ±50 音分内的帧 |
| --- | ---: | ---: | ---: |
| 去掉周期激励 | +0.001 dB | −0.011 dB | 633 / 633 |
| 去掉自由复谱 | −27.81 dB | −29.72 dB | 213 / 633 |
| 去掉噪声 | 约 0 dB | 约 0 dB | 633 / 633 |
| 清零 Z | −20.81 dB | −22.26 dB | 148 / 633 |

自由复谱承载了大部分波形，周期激励对重建音高影响很小。清零 Z 也会改变音量与其他信息，单凭这一项无法断言音高只存于 Z。

## 设计与训练

1. 冻结基础模型。用原音高计算其复谱，特征包括按局部 RMS 归一化的低频幅度和 23 维声学参数。用户修改的音高单独送入[谐波分支](../utvocal/harmonics.py)，避免改动基础解码输入。
2. 两个 128 通道时序残差块预测最多 40 个谐波的相对幅度。用原音量确定整体幅度，按目标频率积分相位。基频有效性和周期性共同控制混合比例。在周期性强的帧替换 5.5 kHz 以下的自由复谱，至 6.5 kHz 渐变，保留原解码的高频和无调成分。
3. 对基础解码波形再分析，估计各谐波相对原始相位轨迹的偏移量，移到目标轨迹后插值合成。低于当帧最大谐波幅度 2.5% 的分量使用基频相位推算，基频也很弱时用零相对偏移。解码全程不读取原始 WAV。
4. 对照训练均使用同一歌手的 25 条训练片段，种子 912，四条一秒裁剪组成一批，训练 1,800 步。原调组只对齐原录音的谐波幅度。配对组每批两条原调、两条随机升降 50–400 音分。通过在原录音对数幅度包络上插值构造移调目标，未使用真实歌手的移调录音。两组共享随机裁剪序列。损失包含归一化幅度平方误差及对数幅度的平滑 L1 误差。

## 结果与限制

[固定分母评测](../experiments/audit_harmonics.py)取 harugakita 和 hato 各自 8–13 秒、13–18 秒，合计四段同歌手的留出录音。它们已用于前轮评测。以**原录音**独立测得的 1,512 个有效基频帧为各组固定分母，按 10 ms 步长测量。输出漏检也计失败。目标为原基频加指定偏移，容差 ±50 音分。连续曲线叠加 0.7 Hz、270 音分的滑音与 5 Hz、42 音分的颤音。

| 解码方法 | 降 200 音分 | 升 200 音分 | 连续曲线 | 原调波形 SNR | 原调 4–10 kHz 误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧模型，直接改条件 | 0.07% | 0.00% | 9.99% | 8.88 dB | 4.64 dB |
| 原调训练，独立振荡器 | 96.63% | 96.83% | 96.43% | −2.61 dB | 5.02 dB |
| 配对训练，独立振荡器 | 96.69% | 96.83% | 96.43% | −2.62 dB | 5.08 dB |
| 配对训练，校正相位 | 98.35% | 98.48% | 98.08% | 8.83 dB | 5.20 dB |

直接驱动振荡器带来了主要的音高跟随改善。比较两组独立振荡器，配对训练使升调时的宽带包络平均误差从 4.36 降至 3.81 dB，降调时从 4.44 降至 3.59 dB。该指标用 200–4,000 Hz 的 20 个重叠高斯滤波器衡量相对能量，只能提示包络变化。校正相位后原调 SNR 恢复，但 4–10 kHz 误差仍高于旧模型。不能由这些数据推断听感优于 UTAU。低基频、强噪声、跨角色与无生物音源还需单独验证。

本机使用校正相位的配对模型，五秒 hato，预热五次，再计时三十次。解码耗时中位数 / P95 为 GTX 1050 Ti 上 30.87 / 35.19 ms、i5-6400 四线程上 186.41 / 208.28 ms。未计入乐谱生成、磁盘读写与编辑器。单独给同一滑音加 −3 dB 增益，实测 −3.00000025 dB。

## 复现

~~~powershell
$root = 'outputs/harmonics-repeat'
& $py experiments/ablate_codec.py --checkpoint $base data/multi/vocal_holdout.wav data/multi/vocal_blind.wav
& $py experiments/train_harmonics.py --checkpoint $base --device cuda --out "$root/paired"
& $py experiments/train_harmonics.py --checkpoint $base --device cuda --unshifted --out "$root/unshifted"
& $py experiments/audit_harmonics.py --checkpoint $base --heads $root --device cuda --out "$root/final"
$head = "$root/paired/head.pt"
& $py experiments/check_pitch.py data/multi/vocal_holdout.wav data/multi/vocal_blind.wav --checkpoint $base --pitch-head $head --out "$root/locked"
& $py experiments/benchmark_trained.py data/multi/vocal_blind.wav --checkpoint $base --pitch-head $head --device cuda
~~~

本机已验证的文件位于 `outputs/harmonics/v1/`。其中 `locked/` 是简短试听，依次为新分支原调重建、降两半音、升两半音，间隔 0.5 秒。该脚本以未编辑重建作参照，和表格的原录音参照不同。`final/` 是完整对照，播放顺序为原录音、旧模型、原调训练、配对训练、相位校正后原调、降调、升调、连续曲线。明细见各目录 report.json。

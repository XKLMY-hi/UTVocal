# 48 kHz 编解码器的本地规模试验

在同一台 GTX 1050 Ti 4 GB、i5-6400、16 GB 内存的开发机上，先验证训练放大、续训和推理成本。参见[先前 8,000 步比较](v2-conditioning.md)和[正式预训练复现](pretrain.md)。本节用原版 V2 周期分析，正式预训练另测 v2.1。以下均为开发结果。

## 训练和覆盖

[放大配方](../recipes/pilot22_scale.json)使用 192 宽度、2,061,571 个参数，批量 12，裁片 0.96 秒，保留每 5 ms 的 64 维 Z。启用高频带功率校正。先跑 1,000 步，再从检查点恢复到 24,000 步。初始验证损失 0.90613，第 8,000、16,000、24,000 步为 0.55233、0.52590、0.51581。最后一个是最佳点，复核通过。验证浮点峰值最高 1.203，输出定点 WAV 需整体限峰，例如 --peak-dbfs -1。

续训 23,000 步实测用时 2,879 秒，包括启动和验证。每步训练中位 119.4 ms，P95 为 124.8 ms。CUDA 张量峰值 515.4 MiB，分配器保留峰值 880 MiB，不含图形桌面、驱动上下文和进程外开销。24,000 步抽取 76.8 小时，3,152 条可用输入全部被选到，覆盖了 98.45% 的训练集 20 ms 位置。按相同采样器模拟 96,000 步约 99.76%。后续主要是重复学习已有录音。

## 相同裁片的重建

固定输入波形、目标分解、位置和推理随机种子。残差探针比较神经支路，统一关闭额外频带校正。表中 SC 为谱收敛误差中位数，越低越好。最后一列对每条的误差差值求平均，按来源分层重采样 5,000 次。歌声只有两名验证歌手，区间描述这些人的录音。

| 验证组 | 8,000 步小模型 | 24,000 步大模型 | 改善数 | 配对均值变化和 95% 区间 |
| --- | ---: | ---: | ---: | --- |
| 歌声 | 0.4159 | 0.2001 | 64/64 | −0.1915 [−0.2165, −0.1675] |
| glass | 0.2256 | 0.1109 | 16/16 | −0.0993 [−0.1197, −0.0807] |
| tube | 0.5354 | 0.3285 | 16/16 | −0.2004 [−0.2367, −0.1672] |

把确定性谐波加回来后，歌声 SC 从 0.14528 到 0.14357，61/64 条下降。幅度远小于单看残差的结果。这里一起改变了宽度、深度、训练量、批量、裁片和高频处理，无法把改善单独归给某一项。更不能把谱误差的降幅当成听感提升百分比。

## 局部代码与音高

固定 105 条真实喉位录音，按[相同线性探针](v2-transfer.md)从 Z 读出原音高，R² 从 0.653 降到 0.145。解析信号却从 0.894 升到 0.949。真实录音跨音高识别喉位由 59 降到 47，元音由 49 降到 40。Z 仍含有相当可读的源音高信息，不能直接作为全局身份。

把目标音高交给解码器，4,320 个变换案例中，337,303 / 337,518 个目标有声帧落在 ±50 音分内，30 个八度错误。最长时长偏差和休止段绝对峰值均为零。日语连续音 k/s/n/m 组使用原录音模板，原录音自身为 152/160，下移八度、原调、上移八度分别为 148、147、131。上移后的辨识率仍需改进。

无生物 UTAU 音源 アンネ・マティコート，project UTAO! / 橘王子（電花類。），按[本地评测说明](v2-corpus.md)只算指标。86 个单元在材质模式的 SC 为 0.4041，自动模式为 0.4043。另 12 个解析材质分别为 0.1333 和 0.4224。高周期强度的非谐波共鸣可能被错误当成歌声，导入器仍需保留显式材质选项。

## 编辑器延迟

同一条五秒日语乐句，开启五条表情和高频随音高编辑，应用已预测的调教曲线。每台设备各做 30 次完整乐句渲染。自动调教时间单独统计，导入和初始化不在渲染计时内。

| 设备 | 初始化 s | 自动调教 P95 ms | 整句 P50 / P95 ms | 最慢 ms | 音符内部 ±50 音分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GTX 1050 Ti | 6.38 | 5.45 | 225 / 288 | 411 | 314/314 |
| i5-6400 | 4.08 | 5.75 | 324 / 524 | 655 | 314/314 |

这里测的是 Python 推理路径。尚不包含 UTvTU 进程通信、编辑器 UI 和音频设备调度。验证最佳权重 SHA-256 为 `a8d9c9283d8de089f1e843854f5588ec4d9c736685120ca070ed5c249c7b7391`。

## 复算

~~~powershell
$small = "outputs/v2/pilot22_200x64/best.pt"
$large = "outputs/v2/pilot22_scale/best.pt"
python experiments/crop_coverage.py --data data/v22_corpus --recipe recipes/pilot22_scale.json --at 8000 16000 --out outputs/check/coverage.json
python experiments/residual_probe.py --verify-recordings --data data/v22_corpus --features data/v22_features --checkpoint $small $large --device cuda --out outputs/check/scale.json
python experiments/pair_residual.py outputs/check/scale.json --out outputs/check/paired-scale.json
python experiments/audit_v2.py --matrix --checkpoint $large --device cuda --out outputs/check/scale-matrix
python experiments/compare_vowels_v2.py --panel ksnm --checkpoint $large --device cuda --out outputs/check/ksnm.json
python experiments/material_audit.py --archive data/eval-anne.zip --base outputs/foundation/light/checkpoint.pt --checkpoint $large --device cuda --out outputs/check/anne.json
foreach ($device in "cpu","cuda") {
    python experiments/check_phrase.py data/tyc --metrics-only --retune-upper --expressions examples/sora.expression.json --tuner outputs/pitch/nit2/tuner.json --expected-pitch outputs/pitch/nit2/sora.json --checkpoint $large --device $device --runs 30 --out outputs/check/phrase-$device
}
~~~

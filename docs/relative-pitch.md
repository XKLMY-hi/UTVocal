# 用孤立元音提供个人音高建议

[共享调教模型](joint-pitch.md)已经从乐谱预测连音和过渡。单个元音不能提供连续两个音符间的滑音证据。这里另外估计能从一段发声直接测到的两种相对变化，测试它们能否迁移到别的歌曲。此功能为可选预推理，默认对既有乐谱预测没有任何影响。

## 导入与曲线

[导入器](../utvocal/joint/voice_pitch.py)只取所选层的日语五个独立元音，支持 CV、VCV 和已有映射的[散采](loose.md)。按 WAV 内容去重，一个录音最多一票。按 oto 的先行发声点确定元音起点，按截尾确定可用时长。不同字头、切分习惯与录音条件都会影响可用证据。材质模式拒绝估计。个人参数单独存放，不能视为公开或匿名数据。

- [起音](../utvocal/joint/modulation.py)至少要 240 ms。比较前 25 至 75 ms 与 135 至 205 ms 的音高中位数。只用有足够周期性、能量和覆盖的区间，且两段差不能超过 200 音分。三条以上取中位数。使用时先减去全局模型已有的起音幅度，再按 n/(n+5) 收缩，限制在 ±80 音分。仅调整歌头和前方至少休止 100 ms 的音，135 ms 后回到原曲线。
- **长音**至少要 900 ms。在收尾前 100 ms 截止，向前取连续 640 ms，去二次趋势后拟合 4.25 至 7.75 Hz 正弦成分。要求至少三周、振幅 10 至 120 音分、解释至少 60% 剩余方差、且前后半段都支持相同相位变化。只在至少三条且半数以上合格长音表现出稳定周期时给出建议。速度取中位数，幅度按覆盖率缩小，上限 80 音分。相位从乐谱重新生成，平滑进入和退出，去掉该音上的平均偏移。
- 这些限制是本次实验参数。拟合得到周期不一定来自演唱颤音。音高表演的绝对相位、舒适音域、滑音习惯无法由普通单音库可靠识别。没有证据时保留基准预测，单音长短不改变个人音色参数。
- 文件只包含版本、有效起音数、相对起音差、长音数、周期长音数、频率和幅度。打分时从整曲参考临时提取同类信息，不保存研究歌手的参数。渲染只使用用户传入的最终曲线，预推理负责提出建议。音色更换和自动重调是两个可独立执行的操作。

## 验证

[跨曲目实验](../experiments/relative_pitch.py)使用 [Kodoku](kodoku.md) 22 人、109 份实唱，仅作本地非商业数值研究。与之前相同，全部曲目按歌手双向分折。参考侧按标注截取元音，起音只读取歌头及较长休止后的位置。短参考取前五个有效起音和前五个有效长音，二者不一定来自相同音符。另一条件取同折所有有效参考。查询仅输入原谱和共享调教模型。整曲的音高目标由两路读数一致的窗给出。未用录音修正谱面调号。**这些参考是歌曲截段，不能当成同人录制的 UTAU 声库与歌曲配对。**

| 方法 | 全部 MAE | 起音前 135 ms | 长音 160 ms 后 | 周期振幅 MAE | ±50 音分内 /505985 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原共享模型 | 110.316 | 145.37 | 84.17 | 8.46 | 343894 |
| 每项前五个有效样本 | 110.399 | 141.29 | 85.31 | 7.85 | 342784 |
| 同人全部参考 | 110.366 | 140.66 | 85.25 | 7.74 | 343051 |
| 同折其他歌手参考 | 110.463 | 145.88 | 85.41 | 11.97 | 342991 |
| 固定 5.3 Hz、19 音分 | 110.693 | 145.37 | 86.82 | 19.45 | 342934 |

单位音分。前三项误差先对每首歌求平均，再对歌手等权。起音 108 首、13,094 窗，长音 83 首、103,036 窗。振幅比较只用 78 首中能在同一谱面时钟上计算的 770 个长音，对实际与建议分别重复同一检测，不要求相位相同。没有明显周期的按零振幅计。

- 44 个参考方向都能提取起音，有 36 个方向具备至少三个长音，只有 8 个方向建议加入颤音。实测 150/770 个长音有周期，全部参考方案建议 163 个。按有无周期分类，正确数从全部关闭的 620 升到 655。频率也在 0.5 Hz 内的有 78 个。这里不能把全部关闭的大量负样本当成正类命中。
- 起音用前五条时，MAE 下降 4.08 音分。22 名歌手配对重抽的 95% 区间为下降 0.54 至 8.59 音分。同人全部参考的起音误差平均下降 4.71，区间覆盖零。自动颤音让长音的逐时刻 MAE 增大 1.08 音分。虽然比固定颤音更符合振幅统计，和完全关闭时相比振幅误差的改善仍不确定。**默认不做个人推断。** 显式给出参数文件时默认只提议起音，长音须单独开启。

### 真实导入及宿主

在 TYC 的普通 G4 组，五个独立元音都有起音证据，标记后的可用元音约为 333 ms，零个达到长音门槛。Chiaki CV 的五个元音各约 1.44 秒，五个都能分析，稳定周期数为零。两种情况都不会额外添加颤音。TYC 五参考与 [sora.ust](../examples/sora.ust) 的共享模型本来已经接近，加入起音证据后只改动 27 帧，最大约 1.83 音分。

把[限制能量修正](held-audio.md)和个人提议同时接到[常驻进程及真实时间轴](local-worker.md)后再次完整测试。启动时按声音顺序分别加载五参考、四参考的音高文件。`preview` 可传 `voice` 选择建议来源。原计划仍能用于另一音色或手动修改。

| 设备 | 启动 ms | 预推理 P95 ms | 48 kHz 合成 P95 ms | 44.1 kHz 合成 P95 ms | C# 手改 +100 的实测中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GTX 1050 Ti | 7257 | 9.51 | 107.54 | 211.84 | 100.019 |
| i5-6400 | 5873 | 8.70 | 400.71 | 655.52 | 100.136 |

每种操作 30 次，完整 PCM 跨进程传输。两端的宿主修改都通过了 55/55 个 ±5 音分的稳定窗检查及绝对时钟重采样一致性检查。取消、过期请求、换音色和重新合成仍通过。和上次计时存在主机负载差异，不能由此声称新路径提升了速度。

## 使用

沿用[常驻进程](local-worker.md)的本地路径和参数。只需预处理一次，私人文件不要加入训练包。

~~~powershell
python -m utvocal pitch-profile data/tyc "$folder/perf-tyc.json" --suffix _G4
python -m utvocal pitch-profile data/tyc "$folder/perf-partial.json" --suffix _G4 --vowels aieo
python -m utvocal pitch-profile data/eval-chiaki/ChiakiCV_tandoku "$folder/perf-cv.json"
python -m utvocal score-plan examples/sora.ust "$folder/preview-relative.json" @clock --intonation outputs/pitch/jointA/pooled.json --pitch-profile "$folder/perf-tyc.json" --pitch-detail both
python -m utvocal score-render examples/sora.ust "$folder/result-relative.json" @clock @joint @dec @models @curves --anchor mean100 --device cuda --profile "$folder/known.json" --pitch "$folder/preview-relative.json" --bound-energy
$style = @("--bound-energy","--pitch-profile","$folder/perf-tyc.json","--pitch-profile","$folder/perf-partial.json","--pitch-detail","both")
foreach ($device in "cuda","cpu") {
    python experiments/worker_probe.py @clock @joint @dec @voices @models @curves @style --device $device --runs 30 --out "$folder/worker-$device-B.json"
    python experiments/editor_probe.py @clock @joint @dec @voices @models @style --device $device --host "$hostDir" --out "$folder/host-$device-B.json"
}
python experiments/relative_pitch.py --held data/eval-kodoku-v2 --model outputs/pitch/jointA/pooled.json --out outputs/pitch/relative-A.json
~~~

`--pitch-detail` 取 `attack`、`sustain` 或 `both`。谱面交接只需传入完整绝对音高数组，宿主不能把已经带 PITD 的结果再次加到建议值上。

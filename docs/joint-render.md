# 从声库预处理到五秒乐句

选择[二阶段的 auxA](refinement.md)和[逐元音均值修正](connected-singing.md)。下方命令使用本机已有的研究权重，只输出统计值。每个输出都需要一个新路径。个人参数、私有声库和训练产物均不随源代码分发。

## 导入与预推理

~~~powershell
$dir = "outputs/joint/bankA"
$field = "outputs/joint/jpB/harmonic-0.5.json"
$timing = @("--timing","outputs/performance/attackV2/timing.json","--tuner","outputs/pitch/nit2/tuner.json")
python -m utvocal joint-profile data/tyc "$dir/single.json" --field $field --suffix _G4
python -m utvocal joint-profile data/tyc "$dir/masked.json" --field $field --suffix _G4 --vowels aieo
python -m utvocal joint-profile data/tyc "$dir/dense.json" --field $field --register-suffix _B3 --register-suffix "_D#4" --register-suffix _G4 --register-suffix _B4
python -m utvocal score-plan examples/sora.ust "$dir/preview.json" @timing --breath-model outputs/joint/breathA/breath.json
~~~

- 示例用[つくよみちゃんUTAU音源（CV.夢前黎）](v2-corpus.md)的普通音阶。依次用五个 80 ms 参考、隐藏 /u/ 的四个参考、四个普通音阶的二十个参考。无后缀的 CV 去掉 `--suffix`，有映射表的用 `--note G4`，有标签的散采可以用 [`--sample-index`](loose.md)。需要稳定有音高的元音。无固定基频的材质继续走[独立合成路径](v2-expression.md)。
- [个人文件](../utvocal/joint/profile.py)包含 5 × 32 个去增益谱系数、元音顺序、各元音覆盖档数和共享谱模型指纹。重复录音不能计两票，每个三半音档的每个元音先平均，再推断缺项。该格式没有存别名、路径、波形和 F0 轨迹，仍然是敏感音色数据。不能当作加密或匿名化。
- 预推理不需要歌手文件。目前自动调教来自通用模型。编辑 `cents_from_A4` 的绝对音分，每帧 5 ms，含首音的前导。不要自行添加第二份基础音高。换气模型可省略。给出时所有 `breaths.notes[].enabled` 初始为 false。对连音显式启用后以 `samples` 指定在韵腹尾部留出的 48 kHz 采样点数，不能占满韵腹。见[换气评估](breath.md)。

## 整句生成

~~~powershell
$joint = @("--field",$field,"--joint-model","outputs/joint/auxA/best.pt","--anchor","mean75","--checkpoint","outputs/v2/continued/best.pt")
$fx = @("--expressions","examples/sora.expression.json","--techniques","examples/sora.techniques.json","--singer-prior","outputs/singer/chosen/singer.pt","--rough-model","outputs/texture/dev2/local_shelf.json")
$flow = @("--texture","flow8","--code-model","outputs/latent/main/flow/predictor.pt","--upper-model","outputs/latent/main/power/upper.pt")
python -m utvocal score-render examples/sora.ust "$dir/score.json" --device cuda --profile "$dir/single.json" --pitch "$dir/preview.json" @timing @joint @fx @flow
~~~

[渲染器](../utvocal/joint/render.py)不再访问原声库。声音模型必须与共享谱模型、时序和音高模型的指纹一致。传入的计划必须匹配本次乐谱和帧数。换声库时可保留同一份预推理音高。未给 `--anchor` 则不校正。改用 `--device cpu` 可在 CPU 上执行。若需要波形，可将目的文件改成新 WAV，遵守各声库授权。

## 预热和首次合成分开计时

~~~powershell
foreach ($device in "cuda","cpu") {
    $base = @("--device",$device,"--threads","4","--runs","30","--profile","$dir/single.json")
    python experiments/score_benchmark.py @base @timing @joint @fx @flow --out "$dir/bench-single-$device-flow.json"
    python experiments/score_benchmark.py @base @timing @joint @fx --out "$dir/bench-single-$device-noise.json"
}
foreach ($profile in "masked","dense") {
    python experiments/score_benchmark.py --device cuda --threads 4 --runs 30 --profile "$dir/$profile.json" @timing @joint @fx @flow --out "$dir/bench-$profile-cuda-flow.json"
}
~~~

[实测程序](../experiments/score_benchmark.py)使用[八音符日语谱](../examples/sora.ust)，预读文件及表情、预测并固定音高后，每次重新做发音时序、声学模型、音色校正、五种表情、三条唱法曲线、波形生成和 CPU 回传。每组预热五次，再做 30 次同步计时。没有使用声学帧缓存或音频缓存，另一次复算要求逐样本相同。模型加载、音高预览和磁盘写入不计入合成时间。

| 设备及参考 | 纹理 | 预推理 P95 ms | 整句中位 ms | 整句 P95 ms | 最大 ms |
|---|---|---:|---:|---:|---:|
| GTX 1050 Ti，五参考 | 噪声 | 6.99 | 45.39 | 53.03 | 62.75 |
| GTX 1050 Ti，五参考 | Flow8 和高次谐波 | 6.81 | 92.06 | 98.47 | 102.53 |
| GTX 1050 Ti，缺 /u/ | Flow8 和高次谐波 | 6.93 | 94.97 | 101.65 | 102.70 |
| GTX 1050 Ti，四音阶 | Flow8 和高次谐波 | 7.46 | 89.78 | 100.14 | 100.95 |
| i5-6400 四线程，五参考 | 噪声 | 6.84 | 171.92 | 201.06 | 217.46 |
| i5-6400 四线程，五参考 | Flow8 和高次谐波 | 6.33 | 344.34 | 456.00 | 1025.86 |

单独用命令行第一次跑 GPU 的五参考 Flow8，加载后准备 398 ms，第一次合成 7,659 ms，明显超过两秒。要把初始化放到编辑器的准备阶段。表中计时说明预热后一个进程内的计算足够快，未包含编辑器传输、混音和播放。

五参考 GPU Flow8 输出 48 kHz 单声道 240,000 点，峰值 0.472。每 10 ms 用 50 ms 观测窗比较音高，距音符两端至少 80 ms 的 322/322 窗都在目标 ±50 音分内。只避开 25 ms 时为 405/410，未检出计错。末音手改 +100 音分，115 个稳定窗的实测变化中位数 +99.98。最早的样本变化在末音之前 1,307 点，约 27.2 ms。噪声路径为提前 120 点。编辑器局部重算必须保留边界余量。这里的检测针对曲线兑现，不能证明缺失元音正确或演唱自然。

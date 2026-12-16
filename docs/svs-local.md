# UTVocal 首轮模型的本机使用

> 下文假设你已有独立导出的模型。公开源码仓库不含训练集、推理权重或声库。刚克隆仓库时可先运行[无需权重的 CPU 自检](../README.md#快速开始)。自行训练请看[预训练说明](svs-pretrain.md)和[首轮导出配置](svs-selection.md)。

这是一份日语 UST 离线推理包。默认采用已锁定的第 10,000 步波形、第 2,000 步乐谱和独立演唱参数。可以先听平均音色，再导入自己有权使用的 UTAU 声库。无需训练数据、原版 UTAU、重采样器或远程服务。这里的包只供本机研究，未包含个人音色、歌声录音、训练断点或 Python 环境。来源、作者和处理记录在 `recipes/svs_sources.json` 中，权重的再分发与商用许可尚未确认。

## 先合成一个五秒乐句

在解压目录打开 PowerShell，使用 64 位 Python 3.12。已有相同依赖时可以直接使用已有环境的 python.exe。在开发仓库里直接操作时，把命令中的 `inference` 换成 `outputs/svs/final/inference`，将个人文件写进本地忽略的输出目录。

~~~powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m utvocal.svs plan examples/sora.ust local/plan.json --model inference --threads 2
& $py -m utvocal.svs render examples/sora.ust local/demo.wav --model inference --pitch local/plan.json --threads 2
~~~

首次安装依赖需要可用的软件包源或本机安装包。上例默认走 CPU。安装了匹配的 CUDA 版 PyTorch 后可给预览、合成和检查命令加 `--device cuda`。本次实测的本机环境为 Python 3.12.10 和 PyTorch 2.7.1+cu118。模型和输入一样时，CPU 与 GPU 的结果仍可能有小量数值差异。

示例预览含 1,000 个音高点。音频为 48 kHz 单声道，共 240,000 个采样点。其他乐句可能带前导辅音，`lead` 给出谱面首拍之前的采样数。命令会拒绝覆盖已有文件，重复运行时给输出换新名字。

## 导入个人声库

将 `D:\MyBank` 替换为声库根目录。下例适合没有音阶后缀的日语声库。若别名带有音阶后缀，在导入命令末尾加上对应的 `--suffix _G4`，或按 prefix.map 使用 `--note G4`。同唱法多层参考可以写成 `--register-suffix _B3 --register-suffix "_D#4" --register-suffix _G4 --register-suffix _B4`。选择一种匹配方式即可。

~~~powershell
& $py -m utvocal joint-profile "D:\MyBank" local/voice.json --field inference/field.json
& $py -m utvocal.svs render examples/sora.ust local/voice.wav --model inference --profile local/voice.json --pitch local/plan.json --threads 2
& $py -m utvocal.svs render examples/sora.ust local/curves.wav --model inference --profile local/voice.json --pitch local/plan.json --expressions examples/sora.expression.json --threads 2
~~~

请检查导入时的 a、i、u、e、o 五项计数。尽量让每列都有清晰的参考元音，本版在完全缺失某个元音时容易唱错。导入文件只和匹配的 `field.json` 一起使用。后续合成只读取音色参数和模型，不再打开声库。音色参数含来源指纹，按个人文件保存。

## 自动调教与编辑

- 复制 `local/plan.json`，按需修改 `cents_from_A4`。每 5 ms 一帧，以 A4 为零，增加 100 为升一个半音。保留完整长度、前导、谱面和模型标识。修改音符或歌词后重新预览。合成时给 `--pitch` 传入修改过的文件。
- `syllable_db` 每音节五个相对电平目标，单位 dB。模型会平滑并限制实际增益。持续音的亮度与音量起伏另由 `vibrato_driver` 驱动。只改音高时保留它。换气建议默认关闭。
- `examples/sora.expression.json` 只适配示例谱面。五条曲线是张力、力度、声带紧张度、性别和气声。张力调节明亮与冲劲，声带紧张度调整从松到挤压的质感。导出音频若超过 −1 dBFS，默认整句等比例衰减。
- 如需从声库估计起音习惯，先用 `python -m utvocal pitch-profile` 生成单独的参数文件，再在 `plan` 阶段指定 `--pitch-profile`。普通音色导入不会自动改变谱面调教。

## 长音颤得太多时

首轮模型很容易在长音中加入明显颤音。可以先用同一段乐谱试一次四分之一深度，比较开头和末尾。以下两条命令可以在平均音色示例之后直接运行。已导入个人声库时，给第二条加上 `--profile local/voice.json`。

~~~powershell
& $py -m utvocal.svs plan examples/sora.ust local/light.json --model inference --vibrato-scale 0.25 --threads 2
& $py -m utvocal.svs render examples/sora.ust local/light.wav --model inference --pitch local/light.json --threads 2
~~~

`--vibrato-scale` 只用于生成预览。1 保留原设定，0 关闭额外的周期颤动，仍保留起音与音符间的过渡。介于二者之间的数值按比例调整颤动深度。若已启用个人声库的持续音习惯，也会对它应用一次相同比例。0.25 是用于听取差异的示例值。渲染会直接使用已确认的预览，不会再次调整。

## 检查和常驻运行

~~~powershell
& $py -m utvocal.svs check --model inference --threads 2 --rounds 5
& $py -m utvocal.worker --svs-model inference --profile local/voice.json --threads 2 --device cpu
~~~

第一条执行本机合成自检。第二条供宿主调用，会等待标准输入请求，手工试听时无需运行。命令行每次启动都要重新加载模型，编辑器的预热后速度请用常驻进程测量。现阶段可以在本地通过宿主接口测试，尚未接入 UTvTU 的图形界面。

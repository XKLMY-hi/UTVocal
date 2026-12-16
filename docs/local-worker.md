# 编辑器常驻渲染与真实 UTvTU 时间轴

在 Windows x64 上用本地模型跑通了两个独立检查。第一项从另一个进程发出乐谱、取出整句音频并计时。第二项从本地 UTvTU 的真实程序集构造乐句，验证自动音高经编辑器的曲线计算后仍能被合成器准确执行。两者均不启动界面、不播放、不写出个人音频。尚未向 UTvTU 注册渲染器。

## 进程间实测

[基准程序](../experiments/worker_probe.py)使用 [sora.ust](../examples/sora.ust) 的 5 秒八音符、[五种表情](../examples/sora.expression.json)和[三种唱法](../examples/sora.techniques.json)。在进程启动时一次加载两个 G4 私人音色，分别提供五个和四个元音。采用[参考内部校准](spectral-calibration.md)、mean100、auxA、联合音高、94,000 步编解码器、Flow8、上部周期性预测。引擎启动后在同一推理线程预热一次，允许四个 CPU 线程。

每列为毫秒。启动包括新建进程、导入依赖、打开权重和预热。收到 ready 后先做一次音高预测和一次完整合成，然后每项单独重复 30 次。计时包含请求 JSON 序列化、发送、等待、读取响应和解包。每轮重新推理，传回全长 PCM，不命中渲染缓存。没有计入启动编辑器、导入声库、宿主混音、播放缓冲或磁盘导出。

| 设备 | 启动 | ready 后首次合成 | 音高 P95 | 48 kHz 中位 / P95 / 最慢 | 44.1 kHz 中位 / P95 / 最慢 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GTX 1050 Ti 4 GB | 7507 | 118 | 8.57 | 97 / 105 / 123 | 171 / 218 / 270 |
| i5-6400 | 6033 | 391 | 8.94 | 386 / 595 / 640 | 448 / 607 / 1039 |

两台设备栏来自同一开发机。预热后，两种输出的 30 次计时均满足两秒目标。冷启动明显超时，需要在导入或打开工程时预热。当前只有单轨短乐句，尚未测多个声库重载或整曲排队。

- 两端各输出 240,000 个 48 kHz 单声道样本。音符边界留 80 ms 后，322/322 个音高窗在目标的 ±50 音分内。只留 25 ms 时为 404/410。保留模型没有检出的帧在分母中。
- 把最后一个音升 100 音分，115 窗的实测变化中位数分别为 100.018 和 100.002。最早改变的样本分别提前 1073 和 1059 个。当前重算整个乐句，局部拼接仍需上下文。
- 同一音高切换另一组参考，波形差的二范数分别为原波形的 8.91% 和 8.92%。该检查证明请求切换生效，无法推断听觉身份。改错乐谱指纹会被拒绝。已接受的取消未返回 PCM，下一次重新合成仍逐样本一致。

## 管道协议

[worker](../utvocal/worker.py) 只处理本机标准输入和输出。启动参数指定可信的本地模型及最多 64 份个人参数。每个请求是一行 UTF-8 JSON，最大 2 MiB。调试信息走标准错误。没有 HTTP 服务，请求不提供可读取的文件路径。

- 首个响应为 `format=utvocal.local.v1`、`op=ready`、`id=0`，含启动时各模型与个人参数的 SHA-256。后续请求带严格递增的正整数 `id`、非负整数 `revision` 和 `op`。二者上限为 2⁵³−1。
- `preview` 需要 `score`。字段 `samples` 与每个 `notes` 项的 `start`、`end` 为相对乐句零点的整数采样，左闭右开。每项还需 `lyric`、`midi`。限 60 秒、2048 音，不允许重叠。返回完整 `plan` 和布尔数组 `editable`。后者只覆盖预测韵腹，不代表真实清浊音真值。
- 带演唱网络的 SVS 模型在 `preview` 中另可指定 `vibrato_scale`，取值 0 到 1，默认 1。0 关闭自动长音颤动，保留音高中心和连接。只对当前请求生效，预览同时给出对应的持续音驱动。修改后原样提交 `plan`，不能在 `render` 的请求外层再传一次比例。
- `render` 需要同一 `score` 和完整 `plan`。可改 `cents_from_A4` 绝对值，保持其他时钟信息。可传 `origin`、`rate`、`voice`、`seed`、`expressions`、`techniques`。输入原点始终是 48 kHz 下的工程绝对采样。输出原点已转换到请求的采样率，并扣除先行发声，允许负数。按绝对端点分别取整，44.1 kHz 使用公共时钟相位对齐的 FIR。
- 每个响应先给一行 JSON，含 `ok`、`id`、`revision` 和 `bytes`，随后恰有指定字节数。成功合成为单声道小端 float32。即使修订过期也要读完并丢弃这些字节。最多八条等待或执行中的重任务，超出收到 `busy`。
- `cancel` 带较早的 `target` 请求号。在结果提交之前可接受取消，已发出的 GPU 计算仍可能运行完。取消响应与渲染结果可能乱序。宿主仍需按修订号丢弃迟到结果。`close` 停止接单，读完在途响应后退出。

## 用真实宿主复核

[C# 夹具](../experiments/editor/Fixture.cs)从本地 `OpenUtau.Core.dll`（SHA-256 前缀 `e29757f04e3c`）的内存快照调用 `PhraseSource.BuildPhrases`。反射只用来构建测试输入，跳过应用服务、目录和声库管理。真实的 `TimeAxis`、`RenderPhrase`、`RenderNote`、`RenderPhone`、PITD 插值及叠加逻辑在程序集里执行。[换算代码](../experiments/editor/HostGrid.cs)使用公开的渲染类型，输出 `RenderPitchResult` 和 `RenderResult`。测试夹具接收完整乐句，暂不处理跨片段的音符、延音链和分开的音素。

[C# 程序](../experiments/editor/EditorProbe.cs)启动上述引擎，按顺序发送预览与渲染，读取带长度的二进制 PCM。[复核脚本](../experiments/editor_probe.py)独立检查字节、首尾位置、整句重采样、波形音高。此处没有跑界面上的采纳命令、撤销、专用缓存或播放。测试中的采纳和锁定通过本地数组模拟。

1. 八个四分音符，前四拍 120 BPM、后四拍 80 BPM。宿主给出的绝对时长为 240,000 个 48 kHz 样本，变速点恰在第 96,000 个。额外测了从 tick 1331 开始、分段与乐句起点不同的相同乐谱。两份相对采样边界完全一致。
2. 以「か」开头。宿主 PITD 网格有 120 tick 前导，实际合成的辅音提前 4,045 个样本。音高帧 1,017 个，926 个落在预测韵腹。与手算分段时钟相比，回写最大误差 0.000114 tick。用布尔掩码保护辅音和锁定点，预置的 −38 音分保持原值。
3. 重新构造已采纳和末音再升 100 音分的两份宿主乐句。逐点检验 PITD 只叠一次。使用最终 MIDI 绝对音分减去 6,900 作为引擎输入。两次合成各有 244,045 个采样。末音两端各避开 100 ms 后，55/55 窗实测变化都在 +100 ±5 音分，GPU 和 CPU 的中位数分别为 100.009、100.130。全句避开音符边界 80 ms 时均为 372/372 窗在给定音高 ±50 音分内。
4. 移动到非零原点的 44.1 kHz 输出从第 57,426 个样本开始，含 3,717 个前导，合计 224,217 个样本。两种设备的结果都与各自 48 kHz 编辑结果按相同绝对原点重采样后逐样本一致。

## 本地命令

先按[参考校准](spectral-calibration.md)制备 `partial.json`，使用[固定面板](joint-bank.md)定义的 `$clock`、`$joint`、`$dec`。已有报告不会覆盖。评测过程只写入本项目下的输出目录。

~~~powershell
$folder = "outputs/joint/bankB"
python -m utvocal joint-profile data/tyc "$folder/known.json" --field outputs/joint/jpB/harmonic-0.5.json --atlas outputs/joint/atlasA.json --suffix _G4
$voices = @("--profile","$folder/known.json","--profile","$folder/partial.json","--anchor","mean100","--intonation","outputs/pitch/jointA/pooled.json")
$models = @("--texture","flow8","--singer-prior","outputs/singer/chosen/singer.pt","--rough-model","outputs/texture/dev2/local_shelf.json")
$curves = @("--expressions","examples/sora.expression.json","--techniques","examples/sora.techniques.json")
$hostDir = (Resolve-Path ../UTvTU-NEXT/work/baseline-check).Path
$artifacts = Join-Path (Get-Location) "outputs/editor"
Push-Location experiments/editor
try {
    dotnet build EditorProbe.csproj -c Release --artifacts-path "$artifacts" --disable-build-servers -p:HostDir="$hostDir"
} finally {
    Pop-Location
}
foreach ($device in "cuda","cpu") {
    python experiments/worker_probe.py @clock @joint @dec @voices @models @curves --device $device --runs 30 --out "$folder/worker-$device-A.json"
    python experiments/editor_probe.py @clock @joint @dec @voices @models --device $device --host "$hostDir" --out "$folder/host-$device-A.json"
}
~~~

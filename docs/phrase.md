# 从 UTAU 声库与 UST 合成一条乐句

2026-12-15 · 第一条乐谱驱动的研究样例为[《そらにひびくうた》](../examples/sora.ust)。八个音符，120 BPM，首尾各有 240 tick 休止，共 5 秒。声库提供发音，乐谱提供歌词、时值与旋律，无需目标乐句的演唱录音。

## 本机复现

准备[基础检查点](foundation.md)与配套的[谐波网络](pitch-control.md)。声库目录须含原有的 oto.ini 与 WAV，多音阶时从根目录读取 prefix.map。以下命令在仓库根目录运行。输出文件须尚未存在。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$bank = 'data/tyc'
$base = 'outputs/foundation/light/checkpoint.pt'
$head = 'outputs/harmonics/v1/paired/head.pt'
$cfg = @('--checkpoint',$base,'--pitch-head',$head,'--device','cuda','--cache','outputs/phrase/cache')
& $py -m utvocal plan $bank examples/sora.ust outputs/my-pitch.json
& $py -m utvocal render $bank examples/sora.ust outputs/my-song.wav @cfg --pitch outputs/my-pitch.json
~~~

CPU 设备将 cuda 改为 cpu。plan 只需乐谱和声库，生成相对 A4 的绝对音分序列。每 5 ms 一帧，首帧中心为 2.5 ms。示例共 1,000 帧，C4 为 −900。可手改数值后传给 render。这里的数值覆盖建议音高，与单录音解码的相对偏移不同。休止中的数值不触发声音。修改歌词、速度、长度或换库后需重新生成对应时间轴。

不提供 `--pitch` 时由规则生成连音过渡与长音颤音。使用 `--flat` 关闭修饰。首个先行发声超出乐谱起点时，输出前补足相应长度，命令回显 lead 采样数，音高曲线也覆盖这段前导。

## 实现范围

1. [乐谱解析与发音选择](../utvocal/score.py)读取单轨 UST 的 Tempo、Length、NoteNum、Lyric 和 R 休止，四分音符为 480 tick。以绝对时间换算边界，支持音符处变速。默认尝试 UTF-8、CP932，声库与乐谱可分别用 `--encoding`、`--ust-encoding` 指定。忽略 UST 原有调教参数、工具路径和执行设置。仅支持最长 60 秒的短句，建议按换气分句。
2. 日语假名优先尝试前一元音加本音的 VCV 别名，休止后取句首形式。再尝试 CV 与句首回退。支持 prefix.map、显式别名及用问号前缀跳过映射。重名或缺音报错。当前不处理完整日语音素转换、促音和特殊延音规则。
3. [预处理与渲染](../utvocal/phrase.py)按先行发声定位发音，短音压缩前导，用重叠参数安排淡入淡出。尽量保持辅音段速度，由后段元音承担主要时长变化。基础网络分析已有采样，缓存幅度特征、相对相位、周期性和高频及无调残差。按新时间轴插值特征，用目标音高驱动[神经谐波分支](../utvocal/harmonics.py)，再叠加残差并交叉淡化。
4. 磁盘缓存按基础检查点、录音哈希和切片边界区分，只处理用到的发音。常驻进程复用 PhraseRenderer，调用 prepare 后可多次 render，手改音高无需重读声库。修改声库文件后重新创建实例。缓存可还原原采样内容，按声库同等保护。暂未实现缓存淘汰和并发写入协调。

## 本地验证

声库为[つくよみちゃんUTAU音源（CV.夢前黎）](https://tyc.rei-yumesaki.net/material/utau/)，按[官方使用条款](https://tyc.rei-yumesaki.net/material/utau/terms/)用于本地推理实验。下载包 SHA-256 为 `50dfc445c8fb65c441c56f47c038c54d48ce6aeacd5d0b783b854ed10c3701b3`。仅取根目录 prefix.map 与多音阶、表情音目录下的 oto.ini 和 WAV，未将示例歌曲作为声库输入。扫描 1,240 个 WAV 和 7,969 条发音，无扫描诊断。本次未使用该声库训练或微调。已有基础模型和谐波网络使用[另一套研究语料](phase0.md)。声库、权重、试听和特征均留在 Git 忽略目录。

~~~powershell
& $py experiments/check_phrase.py $bank @cfg --out outputs/phrase-repeat
~~~

[评测脚本](../experiments/check_phrase.py)使用相同 UST 和八条已缓存特征，预热五次，计时三十次。计时从准备好的乐句与音高开始，到内存中的完整 240,000 点单声道波形为止。包含时间映射、神经推理、拼接和回传，排除磁盘写入与宿主播放。准备时间另计，包含读取乐谱、模型加载、声库扫描、特征加载和预计算，未计 Python 进程启动。

| 设备 | 准备时间 | 五秒渲染 P50 | P95 | 最大值 |
| --- | ---: | ---: | ---: | ---: |
| GTX 1050 Ti | 9.98 s | 56.73 ms | 67.58 ms | 85.61 ms |
| i5-6400 四线程 | 6.73 s | 134.64 ms | 155.00 ms | 160.22 ms |

两个设备的音符内部均有 307 / 314 帧在目标 ±50 音分内，漏检 3 帧计失败。每个音符从乐谱起点后 25 ms 测到该发音淡出终点前 25 ms。GPU 全句共检出 431 个有声帧，397 帧命中，包含发音过渡。检测使用 50 ms 窗、10 ms 步长。手动将末音升高 100 音分，GPU 上 113 个配对帧中位上移 98.96 音分，末音先行发声前的波形逐点不变。

本机 `outputs/phrase/comparison.wav` 依次为无修饰、规则滑音和颤音、末音手动上移，间隔 0.5 秒。三段共用增益。此实验验证的是一条已有发音都齐全的乐句。过渡、齿音和长元音仍可能出现失真。尚未验证相比传统 UTAU 的听感胜率，也未实现独立音色向量、缺音补全、神经音高预测或编辑器接入。

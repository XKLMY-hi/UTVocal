# 从 UTAU 采样到独立解码

2026-12-15 · 当前可用的最小流程是按别名读取一段采样，保存特征，再从特征和同一份检查点重建声音。模型仍需原录音提供发音、音高和细节。尚未训练跨录音共享的角色向量，也不能根据乐谱渲染新乐句。

## 从仓库根目录运行

环境与研究语料范围见[首轮实验](phase0.md)。以下使用 PowerShell。三组测试和声库扫描均无需下载权重或语料。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m unittest discover -s tests -v
& $py experiments/test_phase0.py
& $py experiments/utvtu_timeline.py
& $py -m utvocal scan "voicebanks/MyBank" outputs/bank.json
~~~

[声库读取器](../utvocal/voicebank.py)递归读取 WAV 文件头和各层 oto.ini，读取根目录 prefix.map。报告记录原采样率、声道、别名、五个时间参数、区间、文件和行号。未引用的 WAV 以文件名作为候选。重复别名保留并列出，不自动合并。坏行、越界和缺失文件单列到 diagnostics。检查诊断后再使用结果。

- 优先读取 UTF-8 BOM 或字符集声明。无声明时依次尝试 UTF-8、CP932，也可指定 `--encoding cp932` 或其他编码。自动识别可能有歧义。
- 负 cutoff 表示从 offset 起保留的长度，正 cutoff 从文件尾扣除。原采样率下按左闭右开区间截取，再混为单声道、转换至 48 kHz。先行发声、重叠和辅音长度目前仅记录。
- 传入音名时，先查 prefix.map 组合后的别名，找不到则查原别名。重名时报错。暂不解析 character.yaml、音素转换规则和多声线优先级。已用构造的日语 CV / VCV 配置和本地 28 条散采验证，尚未覆盖第三方完整声库。

### 独立特征文件

以下示例使用本机研究检查点。其他工作区可按照下节复跑，也可用[纯合成数据训练](phase0.md)得到的检查点验证流程。输出文件必须尚未存在。示例中的声库目录、别名和音名按实际内容替换。

~~~powershell
$ckpt = 'outputs/foundation/light/checkpoint.pt'
& $py -m utvocal encode "voicebanks/MyBank" outputs/entry.npz --alias "a か" --note D4 --checkpoint $ckpt
& $py -m utvocal decode outputs/entry.npz outputs/entry.wav --checkpoint $ckpt
& $py -m utvocal reconstruct data/multi/vocal_blind.wav outputs/direct.wav --checkpoint $ckpt
~~~

[特征包](../utvocal/inference.py)格式为 `utvocal.pilot.v1`。每秒 200 帧，每帧含 23 维声学量、相对 A4 的音分和有声标记。每秒另有 50 帧 32 维 Z。末尾补零至 960 个采样点的倍数，解码后按 48 kHz 的原长度裁剪。文件保存检查点 SHA-256，包含优化器的检查点如重新打包，指纹可能改变。特征可以恢复录音内容，按原素材管理。只加载可信的本地文件。

推理默认在 CPU 上执行，可加 `--device cuda`。噪声种子默认 421，可给解码或重建指定 `--seed`。以 10 ms 局部 RMS 对极低电平做渐变静音，避免直接按无声调标记抹去辅音。很轻的尾音仍可能受影响。独立命令输出浮点 WAV。五秒 hato 的跨进程编码再解码与直接重建在 CPU 上逐样本相同，浮点 WAV 的 PEAK 时间戳可不同。

## 四组控制实验

从[首轮多曲加波形误差模型](phase0.md)的第 2,600 步出发。训练集含一名歌手的 25 首歌各五秒及一条合成测试音。四组从相同模型权重重新初始化优化器，固定学习率 0.0002，各训练 1,600 步。前三组仅调整[分频段损失](../utvocal/losses.py)权重。aug 在 light 基础上每四步另加一条合成共振音，循环使用 64 条一秒样本，改变了批量和数据分布。

~~~powershell
$root = 'outputs/repeat'
$common = @('--device','cuda','--data','data/multi','--wave-weight','3','--lr','0.0002',
            '--steps','1600','--init-from','outputs/wave/checkpoint.pt')
& $py experiments/train_codec.py @common --out "$root/control" --band-weight 0
& $py experiments/train_codec.py @common --out "$root/light" --band-weight 0.14
& $py experiments/train_codec.py @common --out "$root/band" --band-weight 0.45
& $py experiments/train_codec.py @common --out "$root/aug" --band-weight 0.14 --resonance
& $py experiments/check_audio.py "$root/light"
& $py experiments/compare_codec.py --root $root --runs control light band aug --device cpu
~~~

中断续跑时将 `--init-from` 换成 `--resume`，指向本组 checkpoint.pt，保留相同配置，指定目标总步数。续跑恢复优化器。训练时检查音频哈希、来源跨组复用和角色划分，比较时核对父检查点、清单、步数及参数。CPU 短测试中，连续训练两步与第一步后续跑的权重、评估历史完全一致。跨硬件及版本结果可能不同。

### 留出片段与试听

取 harugakita、hato 各自的 8–13 秒、13–18 秒，与首轮片段无交叠。同一歌手，两首歌已多次用于评估。另生成一条未参加训练的金属衰减测试音。每个文件按原音、control、light、band、aug 排列，间隔 0.5 秒，共用同一增益。结果在本机 `outputs/foundation/verified/` 下，复跑默认在 `$root/audit/` 下。

| 组别 | 分带权重 | 歌声 SNR ↑ | 4–10 kHz 误差 ↓ | 10–16 kHz 误差 ↓ | 16–24 kHz 误差 ↓ | 金属音 SNR ↑ | 金属音 4–10 kHz 误差 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 0 | 8.94 | 6.70 | 5.73 | 5.78 | −1.44 | 13.73 |
| light | 0.14 | 8.89 | 4.64 | 4.19 | 3.82 | −1.43 | 11.35 |
| band | 0.45 | 8.80 | 3.83 | 3.74 | 3.41 | −1.51 | 13.91 |
| aug | 0.14 | 8.90 | 4.79 | 4.04 | 3.74 | −0.16 | 19.35 |

单位均为 dB。[比较脚本](../experiments/compare_codec.py)按 1,024 点窗、240 点步长计算各频带能量，选取原音该频段能量高于其最大值万分之一且大于 1e−10 的帧，先算逐帧绝对分贝差，再对四个歌声片段等权平均。首轮 check_audio.py 计算整段能量有符号偏差，不能直接对比。金属音两端各留 0.5 秒静音，检查最外侧各三分之一秒。light 的静音 RMS 从 0.00145 降至 0。

**后续实验暂以 light 为基线。** 它降低了歌声各高频段和金属音 4–10 kHz 误差，歌声 SNR 下降约 0.06 dB。band 的歌声频带平均误差更小，但首轮 hato 片段 10–16 kHz 整段能量偏高 5.3 dB。aug 仍不能准确还原新金属音。单种子、客观指标和程序合成信号不足以证明听感提升或无生物声库的角色保真。

## 五秒录音的实测耗时

~~~powershell
& $py experiments/benchmark_trained.py data/multi/vocal_blind.wav --checkpoint $ckpt --device cpu
& $py experiments/benchmark_trained.py data/multi/vocal_blind.wav --checkpoint $ckpt --device cuda
~~~

使用 light 检查点、四个 PyTorch 线程、预热五次、测量三十次。单位为毫秒，每格为 P50 / P95。包含内存中的特征校验及设备传输，排除磁盘读写、模型加载和启动。编码中的声学分析在 CPU 上进行。往返耗时逐次直接测量。

| 设备 | 编码 | 解码 | 编码与解码往返 |
| --- | ---: | ---: | ---: |
| i5-6400 | 280.58 / 311.18 | 63.98 / 86.55 | 343.83 / 386.60 |
| GTX 1050 Ti | 293.60 / 320.65 | 10.70 / 13.52 | 304.28 / 331.10 |

完整五秒乐句的两秒目标还需计入乐谱前端、声学生成、编辑器调度和输出转换。

## 音高编辑检查未通过

本节记录基础模型的问题。后续[谐波分支的干预实验](pitch-control.md)保留了基础模型，并单独验证了可编辑解码。

~~~powershell
& $py experiments/check_pitch.py data/multi/vocal_holdout.wav data/multi/vocal_blind.wav --checkpoint $ckpt --out outputs/pitch-test
~~~

[编辑检查](../experiments/check_pitch.py)只改有声帧的显式音高，固定 Z、其余声学量和噪声。每条试听依次为未修改的重建、降低 200 音分、升高 200 音分。以未修改重建的基频为参照，另用 50 ms 窗、10 ms 步长的归一化相关峰和抛物线插值复测输出。只统计输入标记有声且基准波形可测的帧，并报告编辑后仍可测的数量。检测器另用已知移调的 330 Hz 正弦音与静音校验。

| light 检查点 | 每个方向可测帧 | 要求 −200 音分时的中位变化 | 要求 +200 音分时的中位变化 |
| --- | ---: | ---: | ---: |
| harugakita | 401 / 401 | +0.005 | −0.051 |
| hato | 223 / 223 | −0.007 | −0.003 |

两个方向各 624 帧，均无一帧进入目标 ±50 音分范围。原型能重建录音，却几乎不服从音高修改。测试尚不能区分原因，例如 Z 可能保存了周期细节，或自由复谱分支可能绕过显式激励。下一轮先分别消融这两条路径，加入有目标移调的配对监督，同时检查辅音、无基频段与金属衰减是否受损。保留 light 作为重建基线，暂不将它用作可调教歌声解码器。

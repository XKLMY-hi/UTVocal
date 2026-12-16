# 日语多歌手声学实验的素材和分组

三个来源独立缓存，互不拼接。所有原始录音、乐谱、派生标注、测量、权重都留在本地。仅用这里的许可可追溯的公开版本。实际训练要列明用了哪些集合。用户声库、JSUT 和蠱毒企画等评测资料不在读取清单里。源码许可和第三方数据许可分别处理。

| 来源 | 归属与范围 | 用途 |
| --- | --- | --- |
| [HTS 2.3 NIT SONG070 F001 数据子集](https://hts.sp.nitech.ac.jp/archives/2.3/HTS-demo_NIT-SONG070-F001.tar.bz2) | 名古屋工业大学计算机科学系（2004–2015），HTS Working Group。数据 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。沿用[先前核验](v2-corpus.md)的 31 首 | 保持 19/6/6 首的划分。编解码器此前见过这一位歌手的所有录音，不能据此声称端到端未见 |
| [PJS: Phoneme-balanced Japanese Singing-voice corpus v1.1](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) 与 [PJS Manual Labels v2](https://github.com/UtaUtaUtau/pjs-manual-labels/tree/022d09bffeda9ca122d59a9e5ebfcedd98f5709a) | Junya Koguchi、Shinnosuke Takamichi（2020）。演唱重新对齐的标注由 UtaUtaUtau 提供。两者 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 使用为该语料创作的 100 首歌曲，70/15/15 首。排除朗读和其他音轨 |
| [ACV-001 日语 v1.0 分段版](https://github.com/Archivoice/ACV-001/releases/tag/v1.0_segment) | © YiChen Huang（2025）。演唱 Jonathan Huang / 黃奕晨。见[作者的许可与特别说明](https://github.com/Archivoice/ACV-001#license)及 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 单独的补充研究或跨歌手评估，非日语母语演唱，做过降噪去混响。23 首完整歌曲分 15/4/4 组，共 559 个片段。不能仅凭数据包的许可推定第三方词曲、商业发布等已获授权 |

只保留研究所需的来源标识、归属、改动、校验和。未授权分发的作品不得随仓库或训练包传播。后续开放权重或向远程服务传送素材前，按选定来源和具体发布方式复核许可与归属，特许可的补充材料单独开关。本文未对权重作法律定性。

## 时钟与变换

- 统一转到 48 kHz 单声道。ACV 原档 44.1 kHz 16 位，PJS 以实际 WAV 头的 48 kHz 24 位为准。先峰值归一到 0.8，最大放大 10 倍。整段 5 ms 分析帧，独立保留 5 个高频周期比例，以及 50 ms 窗、10 ms 步长的两路基频测量。绝对采样点用累计边界取整。完整的训练目标包括时长、能量等观测量，不能回流成纯谱面模型的输入。
- NIT 用单音素标签记录实唱，完整上下文标注记录谱面。同一时刻的多个音素共享一个谱面事件，不要求两套边界重合。
- [PJS 读取器](../utvocal/joint/pjs.py)严格使用发布包 MIDI 的 960 ticks/拍和单一速度，独立解析 MusicXML 检查。033 的精确重复事件只保留一次，038 同高同终点的重叠处在下一事件开始时收束上一个事件。其他复音直接报错。100 首中 MIDI 和 XML 在平移整体起点后音列相同的 96 首，起点也相同的 88 首，所有起止 tick 都相同的 34 首。这项比较不包含速度。两份谱面不能简单混用，只有音列一致才能按序取 XML 歌词。音素一律使用 v2 人工标注，不能用实测起点来校正纯谱面预测。
- [ACV 读取器](../utvocal/joint/acv.py)核对原档、解码顺序、CSV、DS 和 LAB。保留组连线与休止。323 个连线中有 134 个涉及休止，不能直接当成连唱。组边界两套标注最大差约 10.15 ms。`jp_002_seg019` 少一项未使用的空滑音标记，单独记录。25 段含非日语音素。其音符划分、音分偏移可能来自实唱，标为 `derived`，排除在独立乐谱音高监督和评测之外。
- [缓存](../experiments/aligned_cache.py)分来源检查全部文件数量、歌曲分区、录音哈希、处理后 PCM 哈希和削波比例。使用时核对预处理代码、版本、逐条特征 SHA-256 和形状。推理、验证、测试与拟合使用的分区应分别记录。

## 复现

按来源页面自行取得原发布包，保持原文件名。NIT 放在 `data/raw`，PJS 放在 `data/raw/pjs`，v2 标注的[指定提交归档](https://github.com/UtaUtaUtau/pjs-manual-labels/archive/022d09bffeda9ca122d59a9e5ebfcedd98f5709a.zip)在同目录命名为 `manual-022d09bffeda9ca122d59a9e5ebfcedd98f5709a.zip`。ACV 放在 `data/raw/acv001`，需要本机独立安装 UnRAR。只从标准输出读取数据，不向磁盘解压第三方路径。命令使用新目录。

~~~powershell
python experiments/prepare_aligned.py --singer nit --out data/joint-A/nit --workers 2
python experiments/prepare_aligned.py --singer pjs --out data/joint-A/pjs
python experiments/prepare_aligned.py --singer acv001 --out data/joint-A/acv001 --workers 2 --unrar "C:\Program Files\WinRAR\UnRAR.exe"
python experiments/audit_aligned.py --data data/joint-A --out outputs/joint/audit.json
~~~

只做 NIT 和 PJS 时，跳过第三条，最后一条加 `--singers nit pjs`。修改预处理逻辑后在新目录重建缓存。

## 2026-12-16 本地检查

[去重检查](../experiments/audit_aligned.py)覆盖 154 首，690 个录音文件，共 7,326.52 秒。单曲归属先确定，再划分片段。下表每格为文件数和秒数。仅前两行有独立谱面，训练部分合计 2,235.82 秒，约 37.3 分钟。没有三份同曲多人的日语训练配对。

| 集合 | 训练 | 验证 | 测试 | 实唱音素 | 有音高事件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NIT | 19 / 1,096.19 | 6 / 355.20 | 6 / 443.93 | 6,753 | 3,444 |
| PJS | 70 / 1,139.63 | 15 / 265.71 | 15 / 206.10 | 7,330 | 3,902 |
| ACV | 371 / 2,550.67 | 107 / 712.50 | 81 / 556.59 | 23,621 | 10,386 |

1. 用八个连续有声音符的音程和相对时值筛查，PJS 内有 24 对命中，另有 PJS 055 与 NIT 054 一对。15 首涉及的 PJS 歌全部进训练，NIT 054 沿用训练归属。其余 85 首按 ID 哈希分组。可重复的短动机不足以证明两首作品相同。
2. 去除静音和吸气标签后，16 音素相同的片段有 120 对，都在同一歌曲中。扫描三个相对频带能量的 500 ms 指纹，没有发现跨文件完全相同的窗口，音频原档与归一化 PCM 也无重复。该筛查不保证检出重唱、非对齐或经过混音处理的内容。
3. 仅在训练集测谱面音高覆盖。两路基频估计相差不超过 35 音分，避开音符两端各 50 ms。逐曲先取偏离谱面音高的绝对值中位数，再取歌曲中位数。NIT 为 32.86 音分，PJS 为 28.50 音分。两组均有可用的稳定窗。ACV 不做这项比较。

# 声纹识别实验复现

[在线研究报告](https://pwicdsummer.github.io/mako-agent-report/voiceprint/) 研究了两个不同的问题。注册人有没有开口？如果有两个人一起说话，能否只写下注册人的内容？

## 直接复算

解压实验包，在含有 `data/` 和 `methods/` 的目录下运行。只需 Python 3.11 标准库。

```bash
python methods/check.py
python methods/summarize.py data/trials.csv
python methods/summarize.py data/repeat.csv
```

首轮 1,200 条与复测 1,000 条分别保存在 `trials.csv`、`repeat.csv`，汇总为 `summary.json`、`summary2.json`。每行是一次指定目标的测试，两个方向共用一对原始句子。第一轮和第二轮使用同一批 20 位说话人，各轮的 220 条注册及测试录音互不重叠。复测不含合成回复。数据列如下。

| 字段 | 含义 |
|---|---|
| pair、target、other、enrollment | 配对编号、目标句、干扰句、注册句。TTS 表示项目合成回复，文件名不公开 |
| scene | clean 本人独说，plus6、equal、minus6 为目标对干扰的 +6、0、−6 dB，absent 仅旁人，playback 混入等强合成回复 |
| seconds、cosine、chars | 波形时长、与注册模板的余弦相似度、规范化后目标字数 |
| sv_ms、sense_ms、film_ms、attn_ms | 逐条验证、普通转写与两种条件转写的热态毫秒数 |
| *_edits、*_length | 相对目标的字符编辑距离、输出长度。noitn 是关闭逆文本规范化的 SenseVoice 对照 |

A 对应 `gate_sense`，B 对应 `film`，C 对应 `attn`。A 若低于阈值，所有目标字记为删除，输出为空，仅计验证时间。通过时计验证和转写耗时之和。为能离线重算其他门槛，所有信号都另有未经门控的模型输出统计。`gate_film` 和 `gate_attn` 是用同批结果推算的串联方案。P95 取升序第 ⌈0.95n⌉ 个值。没有目标时 CER 无定义，改记非空输出次数。输出一两个字也算一次，未触发真实发送。

## 在 CPU 上体验声纹验证

在独立的 Python 环境中安装兼容的 PyTorch、torchaudio 和以下依赖。第一次运行会从 ModelScope 下载 CAM++ 中文 v1.0.0，默认用随包的三条中文样例演示。已有权重时传入本地快照目录即可离线运行。

```bash
python -m pip install modelscope silero-vad numpy soundfile datasets addict simplejson sortedcontainers yacs
python methods/reproduce.py
python methods/reproduce.py --model ./cam --enroll ./reference.wav --clips ./test-wavs
```

可对照 `data/official-example.json`。请将自备的注册录音与测试文件分开。脚本不打开麦克风、不调用 ASR、不保存模板。每个文件重置 VAD 状态，末尾补至少一秒静音。以 16 kHz 每帧 512 采样点模拟，起始帧到第 95 帧隔 3.008 秒，快检波形包含两端共 3.04 秒。整段验证另计，最短半秒。当前回放口径假定等待窗口一直开启。

## 重新跑中文对照实验

完整模型实验在 Linux、Python 3.11、RTX 5070 Ti 上运行。关键版本见 `environment.txt`。先安装与显卡和本机 PyTorch 兼容的 torchaudio、torchvision。以下命令从公开源取得其余组件，第三方下载依赖各自站点可用性。只需复算表格时无需这些权重和录音。

```bash
python -m pip install funasr modelscope silero-vad numpy soundfile datasets addict simplejson sortedcontainers yacs pyarrow rapidfuzz soxr sentencepiece
python methods/prepare_target_asr.py
python -c "from modelscope import snapshot_download as get; get('damo/speech_campplus_sv_zh-cn_16k-common', revision='v1.0.0', local_dir='cam'); get('iic/SenseVoiceSmall', local_dir='sense')"
curl -fL --retry 3 -o aishell.parquet https://huggingface.co/datasets/OmniEvalKit/omnievalkit-dataset/resolve/main/aishell1_test/test-00000-of-00001.parquet
python methods/compare_runtime.py --modelscope cam/examples
python methods/evaluate.py aishell.parquet cam sense methods
python methods/evaluate.py aishell.parquet cam sense methods --repeat
python methods/summarize.py trials.csv
python methods/summarize.py repeat.csv
python methods/verification.py aishell.parquet cam .
```

`prepare_target_asr.py` 固定 [研究代码](https://github.com/YuCeong-May/Unified-TS-ASR) 提交和[两套权重](https://huggingface.co/YuCeong-May/Unified-TS-ASR)的 SHA-256。推理适配器只引用研究仓库新增的模型类，不更换项目内的 FunASR。B 为 speaker-cue-ts-asr-embedding，C 为 speaker-cue-ts-asr-embedding-free。两者都用贪心 CTC 解码，不使用文字线索。核验脚本在两条官方样例和它们的混音上与上游推理对照，并逐张量核对 B 和 A 的 CAM++。这不是对论文整套测试协议的重现。

数据取自 [AISHELL-1 测试集](https://openslr.org/33/) 的 [OmniEvalKit 镜像](https://huggingface.co/datasets/OmniEvalKit/omnievalkit-dataset/tree/main/aishell1_test)。以固定种子 20261216，从每人的 3–6 秒纯汉字标注语音中单独抽注册句和 10 条测试句，注册只取前 5 秒。每轮重新打乱说话人并两两配对。将两条音轨起点对齐，末尾补零至相同长度，调节能量比并将总峰值归一到 0.9。整段能量包含静音。两次指定目标使用完全相同的等强混音。强弱对照中，相同波形换人后信干比变号。注册特征预先缓存，随机打乱任务，前 12 组做预热，随后对完整列表逐条执行。每种方法执行前后都同步 GPU。软件栈、缓存和硬件负载都会影响耗时。

如需核验第 18 对，给首轮命令添加 `--debug public-decodes.json`，筛选 pair 为 18、scene 为 equal 的行。该选项只留存公开语料的转写，默认不生成逐句文本。验证实验 `verification.py` 在单人语音上把每个测试句与 20 份模板比较，误接率和误拒率的平均值最小者入选。如有并列取较低阈值。首轮选出的阈值原样用于复测，两个分母分别是 3,800 和 200。所有对照都复用了说话人，不能把每行当作完全独立的受试者。

## 项目记录与可复现边界

- `data/field-summary.json` 记录了 2026 年 4 月 28 日至 12 月 16 日、164 个有记录日期的 5,926 条对话。5 月 6 日的两组窗口来自本人事后纠正，横轴是写入时间。没有完备的输入渠道与漏句标注。
- 桌面代码为 `core/voice_listener.py` 中的 `_audio_callback`、`_quick_voicelock_check`、`_voicelock_filter`、`_transcribe_with_voicelock`。从当前目录运行 `python methods/replay_desktop.py /path/to/project` 需要该工程及其本地缓存。模板缺失与模板可用两个监听器共享分段结果，转写调用用计数器记录。独立脚本 `reproduce.py` 在同批文件上的分段、分箱和统计与实际回调一致。汇总见 `data/desktop-summary.json`。
- 10 月 12 日桌面日志与 `verify_asr_warmup_20261012.py` 记录同一 5 秒样本的首次与再次 ASR 分别为 10,165.58 和 19.80 ms，预热完成后验证加转写为 37 ms。总预热 17.491 s，样本来自注册录音，仅用于测耗时。
- `python methods/playback.py cam reference.wav replies` 用一条至少 30 秒的单声道 16 kHz 录音做同场压力测试，前 5 秒提取临时模板，之后 25 秒分成 5 条。首轮从 375 条至少 5 秒的回复中固定抽 100 条，每条取前 5 秒，循环配对。见 `data/playback.json`。
- `evaluate.py` 不加 `--tts` 时首轮只跑 1,000 项公开语料任务。另加 `--tts replies` 可用自己的 200 条以上 3–6 秒 WAV 做附加实验。正式首轮从 301 条符合时长的项目合成回复中抽取 200 条，加入公开测试句。私有音频、原始聊天、注册向量与完整工程均不随包发布，相关实验只能复算已公布的统计或用自己的数据重跑。未用真实设备或房间回声做等效性假设。

论文与代码见 [CAM++](https://arxiv.org/abs/2303.00332)、[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)、[Unified Target-Speaker ASR](https://arxiv.org/abs/2609.33853)。试听音频的来源、加工方式与 Apache 2.0 许可见站点的 [NOTICE](https://pwicdsummer.github.io/mako-agent-report/voiceprint/assets/NOTICE.txt)。

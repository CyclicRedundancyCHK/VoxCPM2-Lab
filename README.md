# VoxCPM2 Lab · 声音克隆与调优

用同一段参考音频合成多组样音，盲听比较音色、读音和生成速度。你也可以用已获授权的录音训练 LoRA，或通过 HTTP 和 WebSocket 接入流式语音合成。

仓库包含工作台、命令行工具、[VoxCPM 源码](vendor/VoxCPM)、[实验配置](configs)和一段 [5.28 秒的合成参考音频](voxlab/voice/assets/yundou-neutral-v1.wav)。**模型权重需单独下载**。第一次试用无需录制声音，也无需准备训练数据。

[快速开始](#快速开始) · [调优与训练](docs/调优与训练.md) · [流式服务](docs/流式服务.md) · [常见问题](#常见问题) · [测试记录](#测试记录)

## 快速开始

### 1. 检查环境并克隆仓库

| 准备项 | 要求 |
| --- | --- |
| 系统 | Windows、[Git](https://git-scm.com/install/windows) 和 [WSL2](https://learn.microsoft.com/zh-cn/windows/wsl/install)。Windows 启动脚本使用 `Ubuntu-24.04` |
| 显卡 | 支持 [WSL CUDA](https://learn.microsoft.com/zh-cn/windows/ai/directml/gpu-cuda-in-wsl) 的 NVIDIA 显卡。已测试 RTX 4080 SUPER 16 GB，尚未测定最低显存 |
| 磁盘 | 模型下载缓存和项目副本各约 5 GB，WSL 推理环境约 9 GiB。另需预留安装缓存和实验输出空间 |

在 **Windows PowerShell** 中进入希望保存项目的父目录，执行以下命令。确认 `wsl -l -v` 列出该发行版且版本为 2，`nvidia-smi` 能列出显卡。

```powershell
wsl -l -v
wsl -d Ubuntu-24.04 -- nvidia-smi
```

若还没有该发行版，可在管理员 PowerShell 中运行 `wsl --install -d Ubuntu-24.04`，按提示完成重启和首次用户设置。环境检查通过后，在普通 PowerShell 中克隆仓库并进入 Ubuntu。

```powershell
git clone https://github.com/CyclicRedundancyCHK/VoxCPM2-Lab.git
Set-Location VoxCPM2-Lab
wsl -d Ubuntu-24.04
```

### 2. 在 WSL 中准备模型

在 **Ubuntu 终端** 安装系统依赖。下载工具使用独立的 Python 环境，模型版本由[文件清单](docs/voxcpm2-model-manifest.json)固定。若已有[相同版本的模型](https://huggingface.co/openbmb/VoxCPM2/tree/bffb3df5a29440629464e5e839f4d214c8714c3d)，只需执行前两行，再按[已有模型的安装方法](#已有模型如何安装)指定目录。

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv build-essential ffmpeg libsndfile1
python3.12 -m venv "$HOME/.venvs/vox-download"
"$HOME/.venvs/vox-download/bin/python" -m pip install huggingface_hub==2.8.0
"$HOME/.venvs/vox-download/bin/hf" download openbmb/VoxCPM2 --revision bffb3df5a29440629464e5e839f4d214c8714c3d --cache-dir "$HOME/.cache/huggingface/hub"
```

完成后输入 `exit` 回到 PowerShell。后续实验从本地读取模型，不会自动下载缺失的权重。

### 3. 安装依赖并合成第一句话

在 **PowerShell 的项目根目录** 逐条运行，上一条成功后再继续。

```powershell
.\lab.cmd setup
.\lab.cmd doctor
.\lab.cmd synth --text "春天到了，我们去河边散步吧。"
```

- `setup` 从缓存校验并复制 8 个文件到 `models/VoxCPM2/`，按[版本清单](requirements-tts-wsl.lock)安装推理依赖，应用流式引擎补丁。首次安装需要联网，成功时显示 `READY`。
- `doctor` 检查文件摘要、依赖、源码来源和 CUDA。输出中的 `inference_verified: false` 表示这一步没有执行推理。
- `synth` 才会实际加载模型并生成声音。打开终端打印的 `outputs/日期时间-synth-编号/`，播放 `speech.wav`。输出为 48 kHz 单声道 PCM16 WAV。

下文命令均从项目根目录运行。也可在 WSL 的仓库目录用 `bash lab.sh` 替换 `.\lab.cmd`。例如 `bash lab.sh doctor`。包含空格的路径请加引号。

### 4. 比较样音

**用工作台操作**　双击仓库中的 `工作台.cmd`，或执行 `.\lab.cmd studio --open`。浏览器未自动打开时，访问 `http://127.0.0.1:18193`。

1. 选择“新建实验 → 参数搜索”。首次试用保留默认参数，跳过可选的离线评估。
2. 点击“开始合成”。默认两句文本、两档 CFG 和两档步数共生成 8 条样音。
3. 完成后点击“查看样音”。用空格播放，用 A、B 键同步切换。盲听时会隐藏参数，自然度评分保存在当前浏览器，可导出。

工作台只监听回环地址。关闭网页不会取消任务，等任务完成后在服务终端按 Ctrl+C 退出。

**用命令行生成独立试听页**　运行以下命令，按[对照配置](configs/compare.json)生成 2 句 × 2 轮 × 3 组参数，共 12 条样音。

```powershell
.\lab.cmd compare --include-text
```

用浏览器打开新输出目录中的 `试听对照.html`。移动试听页时请一并保留同目录的 WAV。`--include-text` 会把测试句写入页面，处理私密文本时请省略。

## 接下来可以做什么

| 目标 | 命令或指南 |
| --- | --- |
| 更换参考声音 | [准备授权录音和逐字原文](docs/调优与训练.md#使用自己的录音) |
| 比较续读、音色参考和两者组合 | `.\lab.cmd compare --config configs/modes.json` |
| 批量搜索 CFG 和扩散步数 | `.\lab.cmd tune --config configs/tune.json` |
| 计算字错率和参考音色相似度 | [安装可选评估组件](docs/调优与训练.md#离线评估) |
| 验证 LoRA 单步更新和回载 | `.\lab.cmd lora-smoke` |
| 用自己的语料训练及续训 | [训练清单、检查点和适配器对照](docs/调优与训练.md#训练-lora) |
| 启动流式网关 | `.\lab.cmd serve`，另开终端运行 [HTTP 示例](docs/流式服务.md) |
| 查看两种后端支持的参数 | `.\lab.cmd capabilities` |
| 查看命令参数 | `.\lab.cmd --help` 或 `.\lab.cmd synth --help` |

原生实验可以调整参数和加载 LoRA。流式服务使用[独立部署配置](scripts/voxcpm2/deploy.yaml)，不会自动采用实验参数或训练产物。两种后端不能同时占用项目的 GPU。

## 常见问题

### 已有模型如何安装

在 PowerShell 中用下列命令**替代**常规的 `setup`。把示例路径换成 WSL 可读、直接包含 `config.json` 和 `model.safetensors` 等文件的快照目录。此参数由安装脚本直接读取，Windows 磁盘请使用 `/mnt/盘符/…` 写法。

```powershell
.\lab.cmd setup --model-cache "/mnt/d/models/VoxCPM2"
```

- 提示缓存不完整时，检查下载是否完成、目录层级和修订号。补齐默认缓存后重新运行 `setup`。
- 出现 `MODEL_CHECKSUM_MISMATCH` 时，核对报错文件的大小及 SHA-256，使用正确的快照重新执行 `setup --model-cache`。
- 项目内的 `models/VoxCPM2/` 只允许清单中的 8 个普通文件。不要直接把带有 `.cache`、`.gitattributes` 或符号链接的下载目录放进去。先将自己的文件移到该目录外，再让安装脚本复制。

### 找不到发行版或显卡

Windows 启动脚本固定调用 `Ubuntu-24.04`。如果发行版名称不同，可进入准备好的 Ubuntu 24.04，在项目目录执行 `bash lab.sh setup` 和 `bash lab.sh doctor`。若 WSL 内 `nvidia-smi` 无法列出显卡，请先检查 WSL 版本和 Windows 的 NVIDIA 驱动。项目未提供 CPU 推理流程。

### 显卡被占用或需要更新环境

先等现有任务结束，退出正在运行的 `serve`。用 `.\lab.cmd status` 检查引擎，确认没有使用者后可用 `.\lab.cmd stop` 关闭常驻引擎。更新代码后重跑 `setup` 和 `doctor`。同一 WSL 用户的多个仓库副本共用 `~/.local/share/voxcpm2-lab/` 下的环境、缓存、进程状态和凭据。

旧版用户请检查 `doctor` 的 `versions.av`。项目已将 [PyAV 18.1.0](https://pypi.org/project/av/18.1.0/) 更新到 18.1.1，以修复自定义声道布局的音频解码问题。

### 哪些文件保存在本地

`data/`、`models/`、`outputs/` 和 `checkpoints/` 由 [.gitignore](.gitignore) 排除。训练前自行创建 `data/`，实验输出按次写入 `outputs/`。只使用已获说话人知情同意的录音。参考音频、合成结果和适配器都可能包含可辨认的声音特征，分享前请核对授权范围。

## 测试记录

安装基础环境后可运行离线测试。测试工具需另行安装，测试不需要启动推理服务。

```powershell
.\lab.cmd setup-tests
.\lab.cmd test
```

要在 GPU 上实际检查流式合成、取消和音色删除，运行 `.\lab.cmd smoke`。要测量当前设备的延迟，运行 `.\lab.cmd benchmark --repeat 2`。

以下文档记录不同开发阶段的实验条件、结果与局限。历史样音和原始日志未随源码发布。

- [基础功能与参数对照](docs/验收记录.md)
- [音频输入、会话隔离和异常处理](docs/修复与回归.md)
- [架构、训练恢复和长文本对照](docs/架构升级与回归.md)
- [首包延迟与回归](docs/首包延迟与回归.md)

仓库内的 VoxCPM 源码附有[上游许可证](vendor/VoxCPM/LICENSE)和[文件摘要](vendor/VoxCPM/SHA256SUMS)。

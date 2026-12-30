# 面试助手 (Interview Assistant)

Windows 平台的网络面试实时辅助工具。基于 Windows Core Audio WASAPI 回环直接采集系统音频（面试官提问）或切换麦克风采集本人发言 → 语音转文字 → 结合个人简历与岗位 JD 流式调用 AI 大模型，输出「核心要点 + 口语展开」回答建议。

## 功能特性

- 🎙️ **WASAPI 回环系统音频捕获**：纯 Python 标准库 `ctypes` 直接采集播放端点渲染流，**无需立体声混音、无需虚拟声卡，Zoom / Teams / 腾讯会议运行中完全可用**；设备热插拔或断流时自动重连
- 🔊 **采集设备随时切换**：主界面电平条左侧一键切换监听哪个播放设备（默认跟随系统默认设备），换设备立即生效；指定设备拔掉时自动回退并提示
- 🎤 **麦克风发言模式**：点击「🎤 我要发言」或按 `Ctrl+Shift+M` 切到真实麦克风录制，实时显示录音时长与倒计时预警；结束发言后自动合并面试官上下文与本人语音发给大模型，支持可选「发言结束后自动恢复监听」
- 🛡️ **防共享屏幕隐身 & 老板键**：默认开启 Windows `WDA_EXCLUDEFROMCAPTURE`（Zoom / Teams / 腾讯会议共享屏幕与截屏完全不可见，仅自己屏幕可见）；主界面一键切换隐身、支持不透明度调节与 `Ctrl+Shift+H` 一键隐藏/恢复
- ⚡ **亚 0.5 秒实时流式语音识别**：内置神经网 **Silero VAD（ONNX）** + 30ms 轮询 + 0.40–0.55s 极速断句；说话期间每 300ms 实时刷新当前句字幕，终稿识别优先抢占杜绝锁阻塞；按 `Ctrl+Shift+A` 可在面试官说话中直接抢答
- 🗣️ **双本地 STT 引擎一键切换（免费 + RTX GPU 加速）**：
  - **Whisper（`large-v3-turbo` 等）**：自动挂载 pip 安装的 CUDA 12 运行库解锁 NVIDIA GPU 加速（`int8_float16` + 后台预热），支持原生 `hotwords` 束搜索加权与自然语言 `initial_prompt`
  - **SenseVoice（阿里 FunASR ONNX）**：通过 `sherpa-onnx` 本地运行（<80ms 极速延迟，0 显存占用），专精中文+英文黑话混说与自动标点 ITN；主界面一键切换
- 📚 **领域专词热词包 & 同音词纠错**：内置 AI/大模型、数据、软件工程、云计算、技术支持/SRE、产品设计 6 大词包，结合简历、岗位 JD、自定义热词与同音纠错表（<1ms 纠偏 + 规范技术缩写大小写），并向 LLM 注入容错词表兜底
- 🚀 **LLM 流式输出 & 连接预热**：支持 Claude / OpenAI / Gemini / DeepSeek / 自定义兼容端点，开始监听时自动预热 IPv4 HTTPS/TLS 长连接（0 token 消耗）；流式逐字渲染，默认先给 2–3 条 `【核心要点】` 方便秒看开口，再给 `【口语回答】`
- 🧠 **多轮对话记忆 & 历史问答回溯**：支持保留最近 N 轮上下文应对面试官追问；回答区支持 `◀ / ▶` 历史翻页、`🔒 锁定回答`（防止朗读时被新回答顶掉）、`🧹 新面试` 清空会话、`A- / A+` 字号调节
- ✏️ **问题可编辑 & 自动/手动双模式**：问题框支持直接改错别字或粘贴题目 `Ctrl+Enter` 重新生成；主工具栏一键切换「⚡ 自动模式 / ✋ 手动模式」与「回答语言快捷锁定」
- 📝 **个人简历 + 岗位 JD 管理**：SQLite 本地多套简历管理，新增「岗位 JD」页签，自动提取技能、项目与 JD 关键词汇入 STT 热词与 LLM 语境
- ⚙️ **设置即时热重载 & 连接测试**：修改 API Key、模型、VAD 引擎、本地 STT 引擎、热词、快捷键、隐身、透明度后无需重启即时生效；内置免费 `/models` 连通性测试按钮与本地模型缓存/CUDA 状态显示
- 🌍 **多语言作答**：支持中、英、日、韩、德、法、西；日语自动使用商务敬语（敬語・謙譲語）并对汉字词汇标注平假名读音（ふりがな）
- 🎨 **暗色主题 & 原生系统托盘**：Catppuccin 暗色界面，使用原生 PyQt6 系统托盘（无跨线程崩溃隐患）

## 系统要求

- Windows 10 (2004+) / Windows 11
- Python 3.11+（已在 Python 3.14 实测通过）
- 无需虚拟声卡或编译 C++ 音频扩展
- （可选）NVIDIA GPU + CUDA（由 `ctranslate2` 自动检测加速本地 Whisper）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动应用

```bash
python main.py
```

### 3. 首次配置

1. 在左侧「个人情报」面板填写简历信息与「岗位 JD」，点击「保存」
2. 打开 `文件 → 设置`（所有改动保存后即时生效，无需重启）：
   - **音频**：选择采集的播放设备、麦克风设备、VAD 灵敏度与「发言后自动恢复」
   - **语音识别**：选择优先引擎（`local` / `cloud`）、Whisper 模型（自动显示是否已本地缓存）、自定义识别热词；国内用户建议填写 HF 镜像 `https://hf-mirror.com`
   - **大模型**：选择提供商并填写 API Key、模型与 Endpoint，可点「🔌 测试 LLM 连接」验证连通性
   - **界面**：配置防共享屏幕隐身、窗口不透明度、置顶及三组全局快捷键
3. 点击「开始监听」开始捕获系统音频

## 默认快捷键

| 快捷键 | 功能 | 说明 |
|---|---|---|
| `Ctrl+Shift+A` | 手动捕获最近 15 秒系统音频并生成回答 | 可在设置中修改 |
| `Ctrl+Shift+M` | 切换「我要发言 / 结束发言」（麦克风模式） | 可在设置中修改 |
| `Ctrl+Shift+H` | 老板键：一键隐藏 / 恢复主窗口 | 可在设置中修改 |
| `Ctrl+Enter` | 在问题框中立即生成 / 重新生成回答 | 修改 STT 错字或粘贴文字题目后直接使用 |
| `Ctrl+Q` | 退出程序 | 彻底退出（不最小化到托盘） |

## 配置文件与隐私安全

- 本地配置保存在用户目录：`~/.interview-assistant/settings.json`（**不在项目仓库内，不会被 Git 提交**）
- 个人简历数据库保存在：`data/profiles.db`（已加入 `.gitignore`）
- 运行日志保存在：`~/.interview-assistant/app.log`（自动轮转，单文件上限 5 MB × 3 份）
- 本地 Whisper 模型缓存目录：`data/models/`（已加入 `.gitignore`，首次运行时按需下载）

## 项目结构

```
interview-assistant/
├── main.py                        # 程序入口
├── requirements.txt               # Python 依赖
├── interview_assistant.spec       # PyInstaller 打包配置
├── config/
│   └── settings.py                # 配置加载、默认值与深合并
├── core/
│   ├── audio/
│   │   ├── capture.py             # 采集管理、增量消费游标、麦克风去重与索引恢复
│   │   ├── wasapi_loopback.py     # 纯 ctypes WASAPI 回环采集与断流通知
│   │   └── vad.py                 # 神经网 Silero VAD (ONNX) + 能量阈值 VAD 兜底
│   ├── stt/
│   │   ├── base.py                # STT 抽象、优先引擎路由、纠错与延迟统计
│   │   ├── glossary.py            # 6 大领域专词包、Whisper hotwords 合成与同音纠错
│   │   ├── whisper_local.py       # faster-whisper 本地 GPU/CPU 引擎（CUDA 自动挂载 + 抢占式预览）
│   │   ├── sensevoice_local.py    # 阿里 FunASR SenseVoiceSmall 本地 ONNX 引擎（sherpa-onnx）
│   │   └── cloud_engines.py       # OpenAI 兼容云端 Whisper 引擎
│   ├── llm/
│   │   ├── base.py                # LLM 抽象、流式与多轮历史路由
│   │   ├── claude_client.py       # Anthropic Claude 流式客户端
│   │   ├── openai_client.py       # OpenAI / Gemini / DeepSeek / Custom 流式客户端
│   │   ├── connection_test.py     # 设置页免费 /models 连通性检测
│   │   └── prompt_builder.py      # 要点先行 + 口语展开提示词与多轮历史清洗
│   └── profile/
│       └── manager.py             # SQLite 个人简历 + 岗位 JD 存储与自动迁移
├── ui/
│   ├── main_window.py             # 主窗口编排、热重载与音频状态机
│   ├── profile_panel.py           # 简历与岗位 JD 编辑面板（含线程安全快照与热词提取）
│   ├── answer_panel.py            # 流式回答、可编辑问题框、历史翻页与回答锁定
│   ├── device_combo.py            # 播放端点实时下拉选择器
│   ├── settings_dialog.py         # 设置对话框（含连接测试与缓存状态）
│   ├── hotkey_handler.py          # 多全局快捷键管理
│   ├── tray_icon.py               # 原生 PyQt6 系统托盘
│   └── resources/style.qss        # Catppuccin 暗色样式表
├── utils/
│   ├── window_stealth.py          # Windows WDA_EXCLUDEFROMCAPTURE 防共享屏幕隐身
│   ├── logger.py                  # 轮转日志器
│   └── i18n.py                    # 界面文案
└── tests/                         # 10 套独立回归测试脚本（无测试框架依赖，0 付费 API 调用）
    ├── run_all.py                 # 一键运行全部套件
    ├── test_mic_mode_flow.py      # 麦克风发言模式状态机
    ├── test_ui_rendering.py       # 按钮几何与 QSS 实际像素渲染
    ├── test_settings_roundtrip.py # 设置对话框读写
    ├── test_fixes_and_ux.py       # 核心 Bug 修复与全部 UX 功能离线回归
    ├── test_realtime_stt_upgrade.py # Silero VAD、GPU Whisper、SenseVoice 与热词纠错回归
    ├── test_output_device_selection.py
    ├── test_audio_routing.py
    ├── test_capture_stack.py
    ├── test_app_real_audio.py
    └── test_loopback_real_audio.py
```

## 运行测试

所有测试脚本在离屏 Qt 模式下运行，不弹窗、**不触发任何真实付费 API 调用**：

```bash
python tests/run_all.py              # 运行全部 9 套回归测试
python tests/run_all.py --with-audio # 额外播放 -60 dBFS 测试音校验回环音频内容
python tests/run_all.py --suite test_fixes_and_ux
```

## 许可证

MIT — 详见 [LICENSE](LICENSE)。

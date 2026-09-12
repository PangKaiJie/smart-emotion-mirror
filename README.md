# 智能魔镜 - 情绪分析与语音交互系统

本仓库是大学生创新实践项目“基于情感计算与智能交互的实时情绪识别魔镜系统”的代码与运行资源整理版。

系统基于 Python、OpenCV、Vosk、Pygame、阿里云 DashScope 千问多模态模型和和风天气 API，实现智能魔镜原型：语音唤醒、表情与疲劳分析、智能问候、音乐关怀、日程管理、天气查询和外出提醒。

## 目录

- `project/`：主程序源码与项目说明。
- `audio/`：提示音和本地音乐资源。
- `emoji/`：界面情绪图片资源。
- `vosk-model-small-cn-0.22/`：Vosk 中文离线唤醒模型。

## 快速运行

复制 `.env.example` 为 `.env`，填入本地 API 配置：

```env
DASHSCOPE_API_KEY=your_dashscope_api_key_here
DASHSCOPE_REALTIME_URL=wss://llm-bjup29tr8seuz9ue.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime
DASHSCOPE_REALTIME_MODEL=qwen3.5-omni-flash-realtime
DASHSCOPE_REALTIME_VOICE=Tina
SMART_MIRROR_REALTIME_VOICE=1
QWEATHER_API_KEY=your_qweather_api_key_here
QWEATHER_API_HOST=devapi.qweather.com
```

安装依赖后运行：

```powershell
pip install -r project/requirements.txt
python project/main.py
```

语音交互默认使用 Qwen3.5 Omni Realtime。它通过 WebSocket 持续采集 16 kHz PCM 音频，并以 24 kHz PCM 流式播放回复；音乐、天气和日程等功能由本地工具执行。若需要暂时回退到旧的录音识别流程，将 `SMART_MIRROR_REALTIME_VOICE` 设置为 `0`。

程序默认跳过语音唤醒，直接进入后续功能。如需启用“小芊”唤醒词：

```powershell
$env:SMART_MIRROR_SKIP_WAKE="0"
python project/main.py
```

更完整的说明见 `project/README.txt`。

## 仓库说明

- `.env` 不会提交到仓库。
- `测试.mp4` 体积超过 GitHub 普通仓库单文件限制，已默认忽略；如需上传演示视频，建议使用 Git LFS 或发布到 Releases。
- `前期/`、`中期/`、`原版备份/` 和 `开销账目.xlsx` 属于本地材料，已默认忽略。

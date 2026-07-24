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
QWEATHER_API_KEY=your_qweather_api_key_here
QWEATHER_API_HOST=devapi.qweather.com
```

安装依赖后运行：

```powershell
pip install -r project/requirements.txt
python project/main.py
```

跳过语音唤醒、直接测试后续功能：

```powershell
$env:SMART_MIRROR_SKIP_WAKE="1"
python project/main.py
```

更完整的说明见 `project/README.txt`。

## 仓库说明

- `.env` 不会提交到仓库。
- `测试.mp4` 体积超过 GitHub 普通仓库单文件限制，已默认忽略；如需上传演示视频，建议使用 Git LFS 或发布到 Releases。
- `前期/`、`中期/`、`原版备份/` 和 `开销账目.xlsx` 属于本地材料，已默认忽略。

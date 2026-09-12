import os

# 颜色配置
COLORS = {
    "face_frame": (0, 255, 0),    # 绿色人脸框
    "lock_effect": (0, 255, 255)  # 黄色锁定特效
}

# 窗口和摄像头配置
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# 语音合成配置
def get_tts_config():
    return {
        "enabled": True,
        "voice": os.getenv("DASHSCOPE_REALTIME_VOICE", "Tina"),
        "model": os.getenv("DASHSCOPE_TTS_MODEL", "qwen3.5-omni-flash"),
    }

TTS_CONFIG = get_tts_config()

# HTTP 多模态模型：用于表情分析和旧语音回退流程。
# realtime 模型使用 WebSocket，不能直接替代这里的 HTTP 调用。
MULTIMODAL_MODEL = os.getenv("DASHSCOPE_MULTIMODAL_MODEL", "qwen3.5-omni-flash")

# 音乐播放配置
MUSIC_CONFIG = {
    "enabled": True,  # 是否启用音乐功能
    "default_duration": 40,  # 默认播放时长（秒）
    "music_library_path": "music",  # 音乐库路径
    "audio_files_path": "audio",  # 本地音频文件路径
    "listen_timeout": 10,  # 语音监听超时（秒）
    "phrase_time_limit": 5,  # 单次语音时长限制（秒）
}

# Qwen3.5 Omni Realtime voice conversation configuration
def get_realtime_voice_config():
    """Read after main.py has loaded the repository .env file."""
    return {
        "enabled": os.getenv("SMART_MIRROR_REALTIME_VOICE", "1").lower() in ("1", "true", "yes", "on"),
        "model": os.getenv("DASHSCOPE_REALTIME_MODEL", "qwen3.5-omni-flash-realtime"),
        "url": os.getenv(
            "DASHSCOPE_REALTIME_URL",
            "wss://llm-bjup29tr8seuz9ue.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime",
        ),
        "voice": os.getenv("DASHSCOPE_REALTIME_VOICE", "Tina"),
    }

REALTIME_VOICE_CONFIG = get_realtime_voice_config()

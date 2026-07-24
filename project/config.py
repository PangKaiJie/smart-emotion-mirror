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
TTS_CONFIG = {
    "enabled": True,
    "voice": "Cherry",  # 语音音色
    "model": "qwen3-omni-flash",  # 使用的模型
}

# 音乐播放配置
MUSIC_CONFIG = {
    "enabled": True,  # 是否启用音乐功能
    "default_duration": 40,  # 默认播放时长（秒）
    "music_library_path": "music",  # 音乐库路径
    "audio_files_path": "audio",  # 本地音频文件路径
    "listen_timeout": 10,  # 语音监听超时（秒）
    "phrase_time_limit": 5,  # 单次语音时长限制（秒）
}
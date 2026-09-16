import cv2
import os
os.environ['OPENCV_IO_IGNORE_ICC_PROFILE'] = '1'
import time
import numpy as np
import threading
import requests
from datetime import datetime
from analyzer import ExpressionAnalyzer
from music_player import MusicPlayer
from realtime_info import RealtimeInfoManager
from schedule_manager import ScheduleManager
from intent_analyzer import IntentAnalyzer
from wake_word_detector import WakeWordDetector
from realtime_voice_service import RealtimeVoiceService
import config


def load_env_file():
    """Load local .env values when they are not already set in the environment."""
    candidate_paths = [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"),
    ]
    for env_path in candidate_paths:
        env_path = os.path.abspath(env_path)
        if not os.path.exists(env_path):
            continue
        with open(env_path, "r", encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        break


class ExpressionAnalyzerApp:
    """表情分析器应用"""
    def __init__(self, api_key, skip_wake_word=False):
        self.skip_wake_word = skip_wake_word
        self.analyzer = ExpressionAnalyzer(api_key)
        self.intent_analyzer = IntentAnalyzer(api_key)
        self.realtime_info = RealtimeInfoManager()
        self.music_player = MusicPlayer(api_key, self.realtime_info)
        self.music_player.main_app = self
        self.scheduler_manager = ScheduleManager()
        self.wake_detector = None if skip_wake_word else WakeWordDetector()
        self.current_schedule = None
        self.cap = None
        self.running = False
        self.is_interacting = False
        self.interaction_started = False
        self.start_time = time.time()  # 记录启动时间
        self.auto_restart_interval = 150  # 150秒自动重启
        self.STATE_WAITING = "waiting"      # 等待唤醒
        self.STATE_OPENING = "opening"      # 开场中（表情分析+问候+主动音乐）
        self.STATE_ACTIVE = "active"        # 用户主动对话阶段
        self.STATE_ENDING = "ending"        # 结束中（播放再见）
        self.state = self.STATE_OPENING if skip_wake_word else self.STATE_WAITING
        self.last_active_time = time.time()  # 最后交互时间，用于60秒超时
        self.consecutive_failures = 0        # 连续识别失败次数
        self.emotion_images = self.load_emotion_images()
        self.max_failures = 3
        self.dialog_context = None
        self.music_subdialog_active = False
        self.music_subdialog_type = None
        self._goodbye_played = False
        self.realtime_voice = None
        self.realtime_voice_failed = False
        self._realtime_pending_schedule = False
        self._realtime_pending_music_type = False
        self._realtime_music_type = None
        self._realtime_pending_emotion_music = False
        self._realtime_recommended_music_type = None
        self._realtime_active_announced = False
        if config.REALTIME_VOICE_CONFIG["enabled"]:
            self.realtime_voice = RealtimeVoiceService(
                api_key=api_key,
                url=config.REALTIME_VOICE_CONFIG["url"],
                model=config.REALTIME_VOICE_CONFIG["model"],
                voice=config.REALTIME_VOICE_CONFIG["voice"],
                instructions=(
                    "你是智能魔镜的语音助手小芊。请用自然、简洁、温暖的中文回答。"
                    "本地程序会执行音乐、天气、日程和结束对话等功能。"
                    "你只能根据系统提供的本地执行结果播报，不能自行声称尚未执行的功能已经完成。"
                    "除非系统明确提供语音情绪分析结果，否则不要说‘听您的语气’、‘听起来’或声称从声音判断情绪。"
                    "如果系统要求你只播报指定内容，请严格遵守，不要追加问题或额外建议。"
                    "回复尽量控制在两三句话内，适合语音播放。"
                ),
                on_user_text=self._on_realtime_user_text,
            )

    def _on_realtime_user_text(self, text):
        self.last_active_time = time.time()
        self.consecutive_failures = 0
        was_in_emotion_music_care = self._realtime_pending_emotion_music
        instructions = self._route_realtime_command(text)
        if (
            was_in_emotion_music_care
            and not self._realtime_pending_emotion_music
            and self.state != self.STATE_ENDING
        ):
            print("情绪音乐关怀已完成")
            self._announce_active_stage()
        return instructions

    def _announce_active_stage(self):
        """只在音乐关怀真正结束后输出并标记主动对话阶段。"""
        if not self._realtime_active_announced:
            self._realtime_active_announced = True
            print("已进入主动对话阶段")

    def _route_realtime_command(self, text):
        """Execute explicit commands locally before the model confirms them."""
        command = text.strip().lower()

        if any(word in command for word in ["再见", "拜拜", "结束对话", "退出"]):
            self.state = self.STATE_ENDING
            return None

        music_type = self._extract_music_type(text)

        if self._realtime_pending_emotion_music:
            decline_words = [
                "不用", "不需要", "不想听", "不要听", "不想要", "不用播放",
                "不听", "先不用", "跳过", "不用了", "停一下", "停了"
            ]
            accept_words = ["好", "好的", "可以", "要", "需要", "播放", "来一首", "放吧", "随便"]
            non_music_commands = [
                "天气", "日程", "提醒", "出门", "出去", "帮助", "你是谁", "介绍一下"
            ]

            if any(word in command for word in decline_words):
                self._realtime_pending_emotion_music = False
                return "只播报：好的，那先不播放音乐。"

            if music_type or any(word in command for word in accept_words):
                chosen = music_type or self._realtime_recommended_music_type or "舒缓"
                self._realtime_pending_emotion_music = False
                self._execute_local_action("play_music", {"music_type": chosen})
                return f"只播报：已为您开始播放{chosen}音乐。"

            # 用户已经提出明确的其他功能需求时，结束音乐关怀询问，
            # 继续走正常指令路由，避免把天气或日程误判成音乐回答。
            if not any(word in command for word in non_music_commands):
                recommended = self._realtime_recommended_music_type or "舒缓"
                return f"只说这一句：要不要播放{recommended}音乐？"

            self._realtime_pending_emotion_music = False

        if self._realtime_pending_music_type:
            if music_type or "随便" in command or "都可以" in command:
                chosen = music_type or "舒缓"
                self._realtime_pending_music_type = False
                self._execute_local_action("play_music", {"music_type": chosen})
                return f"只播报：已开始播放{chosen}音乐。"
            if any(word in command for word in ["你倒是放", "快放", "放呀", "放吧", "开始放"]):
                self._realtime_pending_music_type = False
                self._execute_local_action("play_music", {"music_type": "舒缓"})
                return "只播报：已开始播放舒缓音乐。"
            return "只说这一句：请从舒缓、快乐、伤感中选择一种音乐类型。"

        if any(word in command for word in ["换一个", "换首", "再换一个", "再来一首"]):
            chosen = self._realtime_music_type or "舒缓"
            self._execute_local_action("play_music", {"music_type": chosen})
            return f"只播报：已切换到{chosen}音乐。"

        if any(word in command for word in ["停止音乐", "停下音乐", "停音乐", "别放了", "不要放了", "可以停了", "停一下"]):
            self.music_player.stop_music()
            return "只播报：音乐已停止。"

        if music_type and any(word in command for word in ["音乐", "听", "播放", "来点", "放点"]):
            self._execute_local_action("play_music", {"music_type": music_type})
            return f"只播报：已开始播放{music_type}音乐。"

        if any(word in command for word in ["播放音乐", "放音乐", "听音乐", "来点音乐", "放点音乐"]):
            self._realtime_pending_music_type = True
            return "只说这一句：请从舒缓、快乐、伤感中选择一种音乐类型。"

        if self._realtime_pending_schedule and not any(word in command for word in ["日程", "提醒"]):
            schedule = self.scheduler_manager.parse_and_create_schedule(text)
            if schedule:
                self.current_schedule = schedule
                self._realtime_pending_schedule = False
                return f"只播报：日程已创建，{schedule['time']}，{schedule['content']}。"
            return "请告诉用户没有识别出有效的日程时间和内容。"

        if any(word in command for word in ["添加日程", "安排日程", "创建日程", "记一下", "日程", "提醒"]):
            has_time = any(word in command for word in ["点", "时", ":", "：", "上午", "下午", "早上", "晚上", "中午"])
            if has_time:
                schedule = self.scheduler_manager.parse_and_create_schedule(text)
                if schedule:
                    self.current_schedule = schedule
                    return f"只播报：日程已创建，{schedule['time']}，{schedule['content']}。"
                return "请告诉用户没有识别出有效的日程时间。"
            self._realtime_pending_schedule = True
            return "请询问用户想设置的时间和日程内容。"

        if any(word in command for word in ["查询天气", "天气怎么样", "天气如何", "天气"]):
            data = self.realtime_info.get_detailed_weather()
            return f"只根据本地天气数据播报：{self._generate_weather_report(data)}" if data else "只播报：暂时无法获取天气信息。"

        if any(word in command for word in ["外出提醒", "出门提醒", "我要出门", "我要出去"]):
            data = self.realtime_info.get_detailed_weather()
            return f"请根据这条本地天气信息给出简短外出提醒：{self._generate_weather_report(data)}" if data else "只播报：暂时无法获取外出天气信息。"

        return None

    def _execute_local_action(self, name, arguments):
        """执行实时语音路由确认后的本地动作，不依赖模型 Function Calling。"""
        if name == "get_current_weather":
            data = self.realtime_info.get_detailed_weather()
            if not data:
                return "暂时无法获取天气数据。"
            return self._generate_weather_report(data)

        if name == "play_music":
            music_type = arguments.get("music_type", "舒缓")
            self._realtime_music_type = music_type
            folder = self.music_player._get_folder_by_music_type(music_type)
            self.music_player.stop_music()
            threading.Thread(
                target=self.music_player.play_music_from_folder,
                args=(folder,),
                kwargs={"duration": config.MUSIC_CONFIG["default_duration"]},
                daemon=True,
            ).start()
            return f"已开始播放{music_type}音乐。"

        if name == "create_schedule":
            schedule_time = str(arguments.get("schedule_time", "")).strip()
            schedule_content = str(arguments.get("schedule_content", "")).strip()
            if not schedule_time or not schedule_content:
                return "缺少日程时间或内容，暂时没有创建。"
            self.current_schedule = {
                "time": schedule_time,
                "content": schedule_content,
                "created_at": time.time(),
                "reminded": False,
            }
            self.scheduler_manager.current_schedule = self.current_schedule
            return f"日程已创建：{schedule_time}，{schedule_content}。"

        if name == "get_current_state":
            state = self.analyzer.get_latest_result() or {}
            return (
                f"当前情绪：{state.get('emotion_raw', state.get('emotion_category', '平静'))}；"
                f"疲劳程度：{state.get('fatigue_level', '精力尚可')}。"
            )

        if name == "end_conversation":
            self.state = self.STATE_ENDING
            return "对话即将结束。"

        return f"未找到工具：{name}。"
    
    def load_emotion_images(self):
        """加载情绪对应的图片"""
        emotion_images = {}
        try:
            # emoji 资源目录位于项目根目录上一级
            base_path = os.path.dirname(os.path.abspath(__file__))
            emoji_path = os.path.join(base_path, "..", "emoji")
            
            # 积极类 - happy
            happy_path = os.path.join(emoji_path, "happy.png")
            if os.path.exists(happy_path):
                emotion_images["积极"] = cv2.imread(happy_path, cv2.IMREAD_UNCHANGED)
            else:
                print(f"积极情绪图片不存在: {happy_path}")
            
            # 平静类和专注类 - peach
            peace_path = os.path.join(emoji_path, "peace.png")
            if os.path.exists(peace_path):
                emotion_images["平静"] = cv2.imread(peace_path, cv2.IMREAD_UNCHANGED)
                emotion_images["专注"] = emotion_images["平静"]  # 使用同一个图片
            else:
                print(f"平静情绪图片不存在: {peace_path}")
            
            # 疲惫类和低落类 - down
            down_path = os.path.join(emoji_path, "down.png")
            if os.path.exists(down_path):
                emotion_images["疲惫"] = cv2.imread(down_path, cv2.IMREAD_UNCHANGED)
                emotion_images["低落"] = emotion_images["疲惫"]  # 使用同一个图片
            else:
                print(f"疲惫情绪图片不存在: {down_path}")
            
            # 愤怒类 - angry
            angry_path = os.path.join(emoji_path, "angry.png")
            if os.path.exists(angry_path):
                emotion_images["愤怒"] = cv2.imread(angry_path, cv2.IMREAD_UNCHANGED)
            else:
                print(f"愤怒情绪图片不存在: {angry_path}")
            
            # 痛苦类和厌恶类 - disgust
            disgust_path = os.path.join(emoji_path, "disgust.png")
            if os.path.exists(disgust_path):
                emotion_images["痛苦"] = cv2.imread(disgust_path, cv2.IMREAD_UNCHANGED)
                emotion_images["厌恶"] = emotion_images["痛苦"]  # 使用同一个图片
            else:
                print(f"痛苦情绪图片不存在: {disgust_path}")
                
            # 检查是否加载成功
            if emotion_images:
                print(f"成功加载情绪emoji")
            else:
                print("未加载任何情绪图片")
                
        except Exception as e:
            print(f"加载情绪图片时出错: {e}")
            
        return emotion_images
    
    def overlay_image(self, background, overlay, x, y):
        """将带透明通道的图片叠加到背景上"""
        try:
            if overlay is None or overlay.shape[2] != 4:
                return background
                
            h, w = overlay.shape[:2]
            
            # 确保坐标在图像范围内
            if y + h > background.shape[0] or x + w > background.shape[1]:
                return background
            
            # 提取alpha通道
            overlay_rgb = overlay[:, :, :3]
            overlay_alpha = overlay[:, :, 3] / 255.0
            
            # 计算叠加区域
            for c in range(3):
                background[y:y+h, x:x+w, c] = (
                    overlay_alpha * overlay_rgb[:, :, c] + 
                    (1 - overlay_alpha) * background[y:y+h, x:x+w, c]
                )
            
            return background
        except Exception as e:
            print(f"图片叠加错误: {e}")
            return background
        
    def initialize_camera(self):
        """初始化摄像头"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("无法访问摄像头")
            return False
        
        # 设置摄像头分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        
        # 获取帧尺寸用于显示定位
        ret, frame = self.cap.read()
        if ret:
            self.frame_height, self.frame_width = frame.shape[:2]
        
        return True
    
    def _display_analysis_result(self, display_frame, analysis_result, face_rect):
        """在显示画面上绘制分析结果（情绪、状态、疲劳度）"""
        if not analysis_result:
            return display_frame
        
        combined_state = analysis_result.get("combined_state", "状态平稳")
        emotion_raw = analysis_result.get("emotion_raw", "平静")
        emotion_category = analysis_result.get("emotion_category", "平静")
        fatigue_level = analysis_result.get("fatigue_level", "精力尚可")
        
        # 状态颜色映射（可扩展）
        state_colors = {
            "活力充沛": (0, 255, 0),
            "精神饱满": (100, 255, 100),
            "心情愉悦": (255, 215, 0),
            "状态平稳": (180, 180, 200),
            "需要关注": (255, 50, 50),
        }
        
        # 第一行：融合状态
        first_line_color = state_colors.get(combined_state, self.analyzer.get_state_color(combined_state))
        display_frame = self.analyzer.put_chinese_text(
            display_frame, f"状态: {combined_state}", (20, 100), first_line_color
        )
        
        # 第二行：情绪
        emotion_colors = {
            "积极": (255, 200, 0),
            "平静": (180, 180, 200),
            "专注": (100, 150, 255),
            "疲惫": (255, 140, 0),
            "低落": (255, 100, 100),
            "愤怒": (220, 60, 60),
            "痛苦": (200, 50, 50),
            "厌恶": (180, 40, 40),
        }
        second_line_color = emotion_colors.get(emotion_category, (180, 180, 180))
        display_frame = self.analyzer.put_chinese_text(
            display_frame, f"情绪: {emotion_raw}", (20, 160), second_line_color
        )
        
        # 在情绪文本后面添加对应的图片（如果有）
        if self.emotion_images and emotion_category in self.emotion_images:
            try:
                # 估算文本宽度（简单近似）
                text_content = f"情绪: {emotion_raw}"
                text_length = len(text_content.encode('gbk'))  # 中文2字节，英文1字节
                estimated_width = text_length * 15  # 每个字符约15像素
                
                img_x = 20 + estimated_width + 15
                img_y = 160
                
                emotion_img = self.emotion_images[emotion_category]
                if emotion_img is not None:
                    img_size = 35
                    emotion_img_resized = cv2.resize(emotion_img, (img_size, img_size))
                    display_frame = self.overlay_image(display_frame, emotion_img_resized, img_x, img_y)
            except Exception as e:
                print(f"显示情绪图片时出错: {e}")
        
        # 第三行：疲劳度
        fatigue_colors = {
            "精神饱满": (100, 255, 100),
            "精力尚可": (200, 200, 100),
            "建议休息": (255, 100, 0),
        }
        third_line_color = fatigue_colors.get(fatigue_level, (180, 180, 180))
        display_frame = self.analyzer.put_chinese_text(
            display_frame, f"疲劳度: {fatigue_level}", (20, 220), third_line_color
        )
        
        return display_frame

    def display_all_info(self, frame, analysis_result, face_rect=None):
        """显示所有信息 - 添加人脸锁定特效参数"""
        display_frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        
        # 1. 获取常态信息
        realtime_info = self.realtime_info.get_display_info()
        
        # 2. 显示常态信息（右上角）
        time_text = f"{realtime_info['time']}"
        weather_text = realtime_info["weather"]
        
        # 时间（右上角）
        time_x = self.frame_width - 120
        cv2.putText(display_frame, time_text, 
                    (time_x, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        
        # 天气
        weather_x = self.frame_width - 130
        weather_y = 80
        weather_color = (255, 255, 255)  # 默认白色
        if "获取中" in weather_text or "..." in weather_text:
            weather_color = (255, 255, 0)  # 黄色
        elif "失败" in weather_text or "错误" in weather_text:
            weather_color = (255, 0, 0)    # 红色
        
        display_frame = self.analyzer.put_chinese_text(
            display_frame, weather_text, (weather_x, weather_y), weather_color
        )

        # 3. 日程显示（在天气下方）
        schedule_y = 140  # 在天气下方
        if self.current_schedule:
            schedule_text = f"日程: {self.current_schedule['time']} {self.current_schedule['content']}"
            display_frame = self.analyzer.put_chinese_text(
                display_frame,
                schedule_text,
                (self.frame_width - 250, schedule_y),
                (255, 255, 0)  # 黄色
            )
        else:
            display_frame = self.analyzer.put_chinese_text(
                display_frame,
                "暂无日程",
                (self.frame_width - 250, schedule_y),
                (200, 200, 200)  # 灰色
            )
        
        # 4. 显示当前状态（左上角）
        state_text = f"系统状态: {self._get_state_display()}"
        display_frame = self.analyzer.put_chinese_text(
            display_frame, state_text, (20, 40), (200, 200, 200)
        )
        
        # 5. 如果在开场状态且检测到人脸，绘制人脸锁定特效
        if self.state == self.STATE_OPENING and face_rect:
            frame_with_lock = self.analyzer.draw_face_lock_effect(frame.copy(), face_rect)
            display_frame = self.analyzer.draw_face_lock_effect(display_frame, face_rect)
        
        # 6. 显示动态分析结果（如果有）
        if analysis_result and self.state != self.STATE_WAITING:
            display_frame = self._display_analysis_result(display_frame, analysis_result, face_rect)
        
        # 7. 左下角信息显示（音乐播放/录音状态）
        control_y = self.frame_height - 100
        if self.music_player.is_recording:
            display_frame = self.analyzer.put_chinese_text(
                display_frame, 
                "正在聆听您的指令...", 
                (20, control_y), 
                (0, 255, 255)
            )
        elif self.music_player.is_playing and self.music_player.current_music:
            music_name = os.path.basename(self.music_player.current_music)[:20]
            display_frame = self.analyzer.put_chinese_text(
                display_frame, 
                f"正在播放: {music_name}", 
                (20, control_y), 
                (100, 255, 100)
            )
        
        # 8. 底部提示信息
        prompt_y = self.frame_height - 50
        prompt_text = self._get_prompt_text()
        display_frame = self.analyzer.put_chinese_text(
            display_frame, prompt_text, (20, prompt_y), (255, 255, 200)
        )
        
        return display_frame

    def _get_state_display(self):
        """获取状态显示文本"""
        if self.state == self.STATE_WAITING:
            return "等待唤醒"
        elif self.state == self.STATE_OPENING:
            return "开场中..."
        elif self.state == self.STATE_ACTIVE:
            return "对话中"
        elif self.state == self.STATE_ENDING:
            return "即将结束"
        return "未知"

    def _get_prompt_text(self):
        """获取底部提示文本"""
        if self.state == self.STATE_WAITING:
            return "请说'你好小芊'唤醒我"
        elif self.state == self.STATE_OPENING:
            return "正在进行表情分析和语音问候..."
        elif self.state == self.STATE_ACTIVE:
            return "您可以对我说：播放音乐、添加日程、查询天气、外出提醒、帮助、再见"
        elif self.state == self.STATE_ENDING:
            return "对话即将结束..."
        return ""
    
    def run(self):
        """运行应用"""
        if not self.initialize_camera():
            return

        # 启动常态信息管理器
        self.realtime_info.start()

        # 启动唤醒词监听（测试模式下可跳过）
        if self.wake_detector:
            self.wake_detector.start_listening()
        
        self.running = True
        if self.skip_wake_word:
            print("智能魔镜已启动（跳过唤醒词，直接进入开场流程）")
        else:
            print("智能魔镜已启动（等待唤醒）")
        print("显示信息：时间、天气、情绪描述、精力状态、交互状态")
        if not self.skip_wake_word:
            print("唤醒词：你好小芊")
        print(" 按 ESC 键或点击窗口右上角X退出")
        
        cv2.namedWindow('智能魔镜', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('智能魔镜', config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
        
        self.interaction_started = False  # 标记是否已经开始交互
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("无法读取摄像头画面")
                break
            
            # 根据当前状态执行不同逻辑
            if self.state == self.STATE_WAITING:
                self._handle_waiting_state(frame)
            elif self.state == self.STATE_OPENING:
                self._handle_opening_state(frame)
            elif self.state == self.STATE_ACTIVE:
                self._handle_active_state(frame)
            elif self.state == self.STATE_ENDING:
                self._handle_ending_state(frame)
            
            # 检测人脸（仅用于显示，不触发分析）
            face_rect = self.analyzer.detect_faces(frame)
            
            # 获取最新分析结果（用于显示）
            analysis_result = self.analyzer.get_latest_result()
            
            # 显示所有信息
            display_frame = self.display_all_info(frame, analysis_result, face_rect)
            
            cv2.imshow('智能魔镜', display_frame)
            
            # 检查退出
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or cv2.getWindowProperty('智能魔镜', cv2.WND_PROP_VISIBLE) < 1:
                print("\n用户退出程序")
                break
            
            # 空格键手动停止音乐（保留）
            if key == 32:
                if self.music_player.is_playing or self.music_player.current_music:
                    self.music_player.stop_music()
                    print(" 手动停止音乐播放")
        
        self.cleanup()

    def _handle_waiting_state(self, frame):
        """等待唤醒状态：检查唤醒词"""
        if not self.wake_detector:
            self.state = self.STATE_OPENING
            self.interaction_started = False
            return

        if self.wake_detector.is_detected():
            print("\n唤醒成功，开始开场...")
            self.wake_detector.reset_detection()
            self.wake_detector.stop_listening()
            self.state = self.STATE_OPENING
            self.interaction_started = False  # 重置开场标志
            
    def _handle_opening_state(self, frame):
        """开场状态：执行表情分析+问候+主动音乐"""
        if not self.interaction_started:
            # 开始开场流程（复用原有逻辑，但修改为只执行一次）
            self.interaction_started = True
            self.is_interacting = True
            
            # 启动交互线程
            interaction_thread = threading.Thread(
                target=self._perform_opening_interaction, 
                args=(frame.copy(),),
                daemon=True
            )
            interaction_thread.start()

    def _handle_active_state(self, frame):
        """用户主动对话阶段：循环监听用户指令"""
        # 检查60秒超时
        if time.time() - self.last_active_time > 60:
            print("对话超时（60秒无交互）")
            self._goodbye_played = False
            self.state = self.STATE_ENDING
            return

        # New path: one long-lived realtime session replaces the old
        # record -> HTTP ASR -> intent -> HTTP TTS loop.
        if self.realtime_voice and not self.realtime_voice_failed:
            if not self.realtime_voice.is_running:
                try:
                    self.realtime_voice.start()
                except Exception as exc:
                    self.realtime_voice_failed = True
                    print(f"实时语音启动失败，将回退到旧语音流程: {exc}")
            if self.realtime_voice.is_running:
                return
        
        # 如果当前没有在录音、没有在播放音乐、没有在子对话中，开始新一轮监听
        if (not self.music_player.is_listening and 
            not self.music_player.is_playing and 
            not self.music_subdialog_active):
            self._start_user_interaction()

    def _handle_ending_state(self, frame):
        """结束状态：播放再见语音，返回等待"""
        if self.realtime_voice and self.realtime_voice.is_running:
            self.realtime_voice.stop()
        if not hasattr(self, '_ending_played') or not self._ending_played:
            self._ending_played = True
            # 播放再见音频
            if not self._goodbye_played and not (
                self.realtime_voice and not self.realtime_voice_failed
            ):
                self.music_player.play_local_audio("goodbye") 
                self._goodbye_played = True
            time.sleep(2)  # 等待播放
        
        # 重置唤醒检测器，避免残留唤醒触发
        if self.wake_detector:
            self.wake_detector.reset_detection()
            if not self.wake_detector.is_listening:
                self.wake_detector.start_listening()

        # 重置状态
        self.state = self.STATE_WAITING
        self._ending_played = False
        self._goodbye_played = False
        self.consecutive_failures = 0
        self.interaction_started = False
        self.is_interacting = False
        self.analyzer.latest_result = None
        print("返回等待唤醒状态")

    def _perform_opening_interaction(self, frame):
        """执行开场交互（表情分析+问候+主动音乐）"""
        try:
            print("开始表情分析...")
            
            # 1. 分析表情
            analysis_result = self.analyzer.analyze_frame(frame)
            
            if analysis_result:
                analysis_result["timestamp"] = time.time()
                self.analyzer.latest_result = analysis_result
                
                emotion_desc = analysis_result.get("emotion_raw", analysis_result.get("emotion_category", "平静"))
                emotion_category = analysis_result.get("emotion_category", "平静")
                fatigue_level = analysis_result.get("fatigue_level", "精力尚可")
                
                # 2. 获取当前信息并播放问候语
                realtime_info = self.realtime_info.get_display_info()
                current_time = realtime_info["time"]
                current_weather = realtime_info["weather"]
                
                print(f"信息组合: 时间{current_time}, 天气{current_weather}")
                
                # 播放问候语
                self.analyzer.tts_service.generate_and_play_greeting(
                    current_time=current_time,
                    current_weather=current_weather,
                    emotion_desc=emotion_desc,
                    fatigue_level=fatigue_level
                )
                
                # 等待问候语播放完成
                while self.analyzer.tts_service.is_playing:
                    time.sleep(0.1)
                
                realtime_started = False
                if self.realtime_voice and not self.realtime_voice_failed:
                    try:
                        # 实时模式从这里开始接管麦克风，先完成一次情绪驱动的主动音乐关怀，
                        # 再进入用户主动对话，避免情绪识别只影响开场问候。
                        self.realtime_voice.start()
                        realtime_started = self.realtime_voice.is_running
                    except Exception as exc:
                        self.realtime_voice_failed = True
                        print(f"实时语音启动失败，将回退到旧语音流程: {exc}")

                if realtime_started:
                    _, recommended_type, _ = self.music_player.get_audio_and_music_type(
                        emotion_desc, emotion_category, fatigue_level
                    )
                    self._realtime_recommended_music_type = recommended_type
                    self._realtime_pending_emotion_music = True
                    self._realtime_active_announced = False
                    print(f"情绪音乐关怀：根据当前状态推荐{recommended_type}音乐")
                    care_text = (
                        f"根据刚才的状态分析，您当前情绪是{emotion_desc}，{fatigue_level}，"
                        f"要不要听点{recommended_type}音乐？"
                    )
                    self.realtime_voice.respond_with_instructions(
                        f"只原样播报这一句话，不要改写、补充或推断：{care_text}"
                    )
                    print("情绪音乐关怀已启动，等待用户确认")
                else:
                    # Legacy fallback path.
                    print("询问日程安排...")
                    self.music_player.play_local_audio("schedule")
                    schedule_audio = self.music_player.record_voice_command(timeout=10, phrase_time_limit=7)
                    if schedule_audio:
                        schedule_text = self.music_player.recognize_speech(schedule_audio)
                        if schedule_text:
                            print(f"识别到的日程: {schedule_text}")
                            self.current_schedule = self.scheduler_manager.parse_and_create_schedule(schedule_text)

                    print("进行主动音乐关怀...")
                    music_success = self.music_player.process_music_interaction(
                        emotion_desc, emotion_category, fatigue_level
                    )
                    if music_success:
                        print("音乐已播放，等待播放完成后进入主动阶段")
                    else:
                        print("未播放音乐，直接进入主动阶段")

                if realtime_started:
                    print("开场基础流程完成，等待音乐关怀确认")
                else:
                    print("开场流程完成")
                
            else:
                print("表情分析失败，跳过开场")
            
        except Exception as e:
            print(f"开场交互过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 开场结束后进入主动对话阶段
            self.is_interacting = False
            if self.state != self.STATE_ENDING:
                self.state = self.STATE_ACTIVE
            self.last_active_time = time.time()
            if self.state == self.STATE_ACTIVE and not self._realtime_pending_emotion_music:
                self._announce_active_stage()
    
    def cleanup(self):
        """清理资源"""
        self.running = False
        self.interaction_started = False
        self.is_interacting = False
        self.realtime_info.stop()

        if self.realtime_voice:
            self.realtime_voice.stop()
        
        # 停止音乐播放
        if hasattr(self, 'music_player'):
            self.music_player.stop_music()

        if self.wake_detector:
            self.wake_detector.stop_listening()
        
        if self.cap:
            self.cap.release()
            self.cap = None
        cv2.destroyAllWindows()
        
        # 显示最终统计
        stats = self.analyzer.get_analysis_stats()
        print(f"\n分析统计:")
        print(f"总分析次数: {stats['total_analysis']}")
        print(f"成功分析次数: {stats['successful_analysis']}")
        print(f"成功率: {stats['success_rate']}")

    def _start_user_interaction(self):
        """启动用户主动对话的交互循环"""
        if self.music_player.is_listening or self.music_player.is_playing:
            return
        
        # 启动新的监听线程
        thread = threading.Thread(target=self._user_interaction_loop, daemon=True)
        thread.start()

    def _user_interaction_loop(self):
        """用户主动对话循环"""
        try:
            self.music_player.is_listening = True
            
            # 录制用户语音
            audio = self.music_player.record_voice_command(timeout=10, phrase_time_limit=5)
            
            if not audio:
                print("未检测到语音")
                self.music_player.is_listening = False
                return
            
            # 识别语音
            user_speech = self.music_player.recognize_speech(audio)
            
            if not user_speech:
                print("语音识别失败")
                self._handle_recognition_failure()
                return
            
            print(f"用户: {user_speech}")
            
            # 重置连续失败计数
            self.consecutive_failures = 0
            self.last_active_time = time.time()
            
            # 分析意图
            intent_result = self.intent_analyzer.analyze_intent(user_speech, self.dialog_context)
            print(f"意图分析: {intent_result}")
            
            # 处理意图
            if self.intent_analyzer.is_music_intent(intent_result):
                self._handle_music_intent(intent_result)
            elif self.intent_analyzer.is_schedule_intent(intent_result):
                self._handle_schedule_intent(intent_result)
            elif self.intent_analyzer.is_weather_intent(intent_result):
                self._handle_weather_intent(intent_result)
            elif self.intent_analyzer.is_outdoor_intent(intent_result):
                self._handle_outdoor_intent(intent_result)
            elif self.intent_analyzer.is_help_intent(intent_result):
                self._handle_help_intent()
            elif self.intent_analyzer.is_goodbye_intent(intent_result):
                self._handle_goodbye_intent()
            else:
                self._handle_unknown_intent(user_speech)
            
            if self.state != self.STATE_ENDING:
                self.last_active_time = time.time()

        except Exception as e:
            print(f"用户交互循环错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.music_player.is_listening = False

    def _handle_music_intent(self, intent_result):
        """处理音乐意图"""
        params = intent_result.get("params", {})
        music_type = params.get("music_type")
        
        # 情况1：用户明确指定了音乐类型
        if music_type:
            print(f"用户指定音乐类型: {music_type}")
            folder = self.music_player._get_folder_by_music_type(music_type)
            
            # 播放确认
            self.music_player.play_local_audio("will_play")
            time.sleep(1)
            
            # 播放音乐
            self.music_player.play_music_from_folder(folder, duration=40)
        
        # 情况2：用户只说"播放音乐"，未指定类型，启动子对话
        else:
            print("用户未指定音乐类型，启动子对话")
            self._start_music_subdialog()

    def _start_music_subdialog(self):
        """启动音乐子对话 - 询问用户想听什么类型"""
        try:
            self.music_subdialog_active = True
            
            # 播放询问音频
            self.music_player.play_local_audio("ask_music_type")
            
            # 录制用户回应
            audio = self.music_player.record_voice_command(timeout=10, phrase_time_limit=5)
            
            if not audio:
                print("未检测到语音，结束音乐子对话")
                self.music_subdialog_active = False
                return
            
            # 识别语音
            user_speech = self.music_player.recognize_speech(audio)
            
            if not user_speech:
                print("语音识别失败")
                self._handle_recognition_failure()
                self.music_subdialog_active = False
                return
            
            print(f"用户回应: {user_speech}")
            
            # 分析用户指定的音乐类型
            music_type = self._extract_music_type(user_speech)
            
            if music_type:
                print(f"检测到音乐类型: {music_type}")
                folder = self.music_player._get_folder_by_music_type(music_type)
                
                self.music_player.play_local_audio("will_play")
                time.sleep(1)
                self.music_player.play_music_from_folder(folder, duration=40)
            else:
                # 如果仍无法识别类型，使用默认类型
                print("无法识别音乐类型，使用默认")
                self.music_player.play_local_audio("will_play")
                time.sleep(1)
                self.music_player.play_music_from_folder("Music1", duration=40)
            
        except Exception as e:
            print(f"音乐子对话失败: {e}")
        finally:
            self.music_subdialog_active = False

    def _extract_music_type(self, text):
        """从文本中提取音乐类型"""
        text_lower = text.lower()
        
        # 音乐类型关键词
        music_types = {
            "伤感": ["伤感", "悲伤", "忧郁", "难过", "emo"],
            "动感": ["动感", "激情", "劲爆", "激烈", "摇滚", "high"],
            "舒缓": ["舒缓", "轻松", "放松", "平静", "安静", "轻柔", "轻音乐"],
            "快乐": ["快乐", "开心", "愉快", "欢乐", "欢快"],
        }
        
        for music_type, keywords in music_types.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return music_type
        
        return None
    
    def _handle_schedule_intent(self, intent_result):
        """处理日程意图"""
        params = intent_result.get("params", {})
        schedule_time = params.get("schedule_time")
        schedule_content = params.get("schedule_content")
        
        # 如果大模型已经提取了完整信息，直接创建
        if schedule_time and schedule_content:
            self.current_schedule = {
                'time': schedule_time,
                'content': schedule_content,
                'created_at': time.time(),
                'reminded': False
            }
            
            print(f"创建日程成功: {schedule_time} {schedule_content}")
            self.music_player.play_local_audio("schedule_created")  
        
        else:
            # 如果没有提取完整信息，走原有流程
            print("询问日程详情...")
            self.music_player.play_local_audio("schedule")
            
            schedule_audio = self.music_player.record_voice_command(timeout=10, phrase_time_limit=7)
            if schedule_audio:
                schedule_text = self.music_player.recognize_speech(schedule_audio)
                if schedule_text:
                    print(f"识别到的日程: {schedule_text}")
                    self.current_schedule = self.scheduler_manager.parse_and_create_schedule(schedule_text)

    def _handle_weather_intent(self, intent_result):
        """处理天气查询意图"""
        params = intent_result.get("params", {})
        city = params.get("city", "上海")
        
        print(f"查询{city}天气...")
        
        # 获取天气数据
        detailed_weather = self.realtime_info.get_detailed_weather()
        
        if detailed_weather:
            # 生成天气播报文本
            weather_text = self._generate_weather_report(detailed_weather)
            
            # 播放天气信息
            self.music_player.generate_and_play_advice_voice(weather_text)
        else:
            # 获取失败
            self.music_player.play_local_audio("weather_failed")

        self.last_active_time = time.time()  # 更新最后交互时间

    def _generate_weather_report(self, weather_data):
        """生成天气播报文本"""
        city = weather_data.get('city', '上海')
        weather = weather_data.get('weather', '晴')
        temp = weather_data.get('temp', '20')
        feels_like = weather_data.get('feelsLike', temp)
        wind = weather_data.get('wind', '微风')
        humidity = weather_data.get('humidity', '60%')
        
        return f"{city}当前天气{weather}，温度{temp}度，体感温度{feels_like}度，{wind}，湿度{humidity}"

    def _handle_outdoor_intent(self, intent_result):
        """处理外出提醒意图"""
        print("处理外出提醒...")
        
        # 获取天气数据
        detailed_weather = self.realtime_info.get_detailed_weather()
        
        if detailed_weather:
            # 使用原有逻辑生成外出建议
            advice = self.music_player.generate_outdoor_advice(detailed_weather)
            self.music_player.generate_and_play_advice_voice(advice)
            
            # 如果有日程，提醒日程
            if self.current_schedule:
                time.sleep(1)  # 稍作停顿
                self.music_player.play_schedule_reminder(self.current_schedule)
        else:
            self.music_player.play_local_audio("weather_failed")

        # 外出提醒完成后自动结束对话
        print("外出提醒完成，结束对话")
        self._goodbye_played = True  # 标记为已播放
        self.music_player.play_local_audio("goodbye")  # 播放再见音频
        self.state = self.STATE_ENDING

    def _handle_help_intent(self):
        """处理帮助意图"""
        print("播放帮助信息...")
        # 播放帮助音频
        self.music_player.play_local_audio("help")  

    def _handle_goodbye_intent(self):
        """处理结束对话意图"""
        print("结束对话...")
        self._goodbye_played = True
        
        # 播放再见音频
        self.music_player.play_local_audio("goodbye")  
        
        # 切换到结束状态
        self.state = self.STATE_ENDING

    def _handle_unknown_intent(self, user_speech):
        """处理未知意图"""
        print("无法理解用户意图")
        
        # 播放未理解音频
        self.music_player.play_local_audio("not_understood")
        
        # 增加连续失败计数
        self.consecutive_failures += 1
        
        # 检查是否超过最大失败次数
        if self.consecutive_failures >= self.max_failures:
            print(f"连续{self.max_failures}次无法理解，结束对话")
            self.music_player.play_local_audio("too_many_failures")  
            time.sleep(2)
            self.state = self.STATE_ENDING

    def _handle_recognition_failure(self):
        """处理语音识别失败"""
        self.consecutive_failures += 1
        
        if self.consecutive_failures >= self.max_failures:
            print(f"连续{self.max_failures}次识别失败，结束对话")
            self.music_player.play_local_audio("too_many_failures")
            time.sleep(2)
            self.state = self.STATE_ENDING
        else:
            # 播放未理解音频，让用户重试
            self.music_player.play_local_audio("not_understood")

def main():
    load_env_file()

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置环境变量 DASHSCOPE_API_KEY")

    # config is imported before load_env_file(); refresh env-backed settings now.
    config.TTS_CONFIG = config.get_tts_config()
    config.REALTIME_VOICE_CONFIG = config.get_realtime_voice_config()
    # 默认不启动唤醒词，直接进入开场流程；设置为 0 才启用 Vosk 唤醒。
    skip_wake_word = os.getenv("SMART_MIRROR_SKIP_WAKE", "1").lower() in ("1", "true", "yes", "on")
    app = ExpressionAnalyzerApp(api_key, skip_wake_word=skip_wake_word)
    app.run()

if __name__ == "__main__":
    main()

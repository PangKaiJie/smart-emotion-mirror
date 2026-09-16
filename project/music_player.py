import os
import base64
import time
import threading
import pygame
import speech_recognition as sr
from openai import OpenAI
import json
import config

class MusicPlayer:
    """音乐播放器 - 提供基于情绪的音乐推荐和播放功能"""
    
    def __init__(self, api_key, realtime_info=None):
        self.api_key = api_key
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        
        self.realtime_info = realtime_info

        # 初始化pygame混音器
        pygame.mixer.init()
        
        # 状态标志
        self.is_playing = False
        self.is_listening = False
        self.current_music = None
        self.is_recording = False
        self._music_playback_id = 0
        
        # 情绪到音乐类型的映射
        self.emotion_music_map = {
            # 情绪: (默认音乐类型, 对应文件夹, 询问音频)
            "积极": ("快乐", "Music1", "state_good"),
            "平静": ("快乐", "Music1", "state_good"),
            "专注": ("快乐", "Music1", "state_good"),
            "疲惫": ("舒缓", "Music2", "state_tired"),
            "低落": ("伤感", "Music3", "state_down"),
            "愤怒": ("舒缓", "Music2", "state_bad"),
            "痛苦": ("舒缓", "Music2", "state_bad"),
            "厌恶": ("舒缓", "Music2", "state_bad"),
        }
        
        # 语音识别器
        self.recognizer = sr.Recognizer()
        
        # 本地音频文件
        self.local_audios = {
        "state_good": "audio/state_good.mp3",    # 积极状态询问音频
        "state_tired": "audio/state_tired.mp3",  # 疲劳状态询问音频
        "state_bad": "audio/state_bad.mp3",      # 愤怒/厌恶状态询问音频
        "state_down": "audio/state_down.mp3",    # 低落状态询问音频
        "will_play": "audio/will_play.mp3",      # "好的，马上为您播放"
        "else_need": "audio/else_need.mp3",      # "好的，如果您需要音乐随时告诉我"
        "not_understood": "audio/not_understood.mp3",  # "抱歉，我没有理解您的意思"
        "no_music_found": "audio/no_music_found.mp3",   # "抱歉，暂时没有找到合适的音乐"
        "schedule": "audio/schedule.mp3",        # 日程询问音频
        "ask_music_type": "audio/ask_music_type.mp3",
        "schedule_created": "audio/schedule_created.mp3",
        "weather_failed": "audio/weather_failed.mp3",
        "help": "audio/help.mp3",
        "goodbye": "audio/goodbye.mp3",
        "too_many_failures": "audio/too_many_failures.mp3",
        "timeout_prompt": "audio/timeout_prompt.mp3"
    }
        
        # 确保音频目录存在
        os.makedirs("audio", exist_ok=True)
    
    def get_audio_and_music_type(self, emotion_desc, emotion_category, fatigue_level):
        """根据情绪和疲劳状态确定播放的询问音频和默认音乐类型"""
        
        # 规则1: 情绪是积极/平静/专注且疲劳状态是精神饱满/精力尚可
        if emotion_category in ["积极", "平静", "专注"] and fatigue_level in ["精神饱满", "精力尚可"]:
            return "state_good", "快乐", "Music1"
        
        # 规则2: 情绪是积极/平静/专注且疲劳状态是建议休息，或情绪是疲惫
        elif (emotion_category in ["积极", "平静", "专注"] and fatigue_level == "建议休息") or emotion_category == "疲惫":
            return "state_tired", "舒缓", "Music2"

        # 规则3: 情绪是愤怒/厌恶/痛苦
        elif emotion_category in ["愤怒", "厌恶", "痛苦"]:
            return "state_bad", "舒缓", "Music2"
        
        # 规则4: 情绪是低落
        elif emotion_category == "低落":
            return "state_down", "伤感", "Music3"
        
        # 默认情况
        else:
            return "state_good", "快乐", "Music1"
    
    def play_local_audio(self, audio_key):
        """播放本地音频文件"""
        try:
            if audio_key in self.local_audios and os.path.exists(self.local_audios[audio_key]):
                pygame.mixer.music.load(self.local_audios[audio_key])
                pygame.mixer.music.play()
                
                # 等待播放完成
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                    
                return True
            else:
                return False
        except Exception as e:
            print(f"播放本地音频失败: {e}")
            return False
    
    def record_voice_command(self, timeout=5, phrase_time_limit=None):
        """录制语音指令"""
        try:
            self.is_recording = True

            with sr.Microphone() as source:
                print("正在聆听您的指令...（请说话）")
                
                # 调整环境噪音
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                
                # 录制音频
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
                
                return audio
                
        except sr.WaitTimeoutError:
            print("录音超时，未检测到语音")
            return None
        except Exception as e:
            print(f"录音失败: {e}")
            return None
        finally:
            self.is_recording = False
    
    def recognize_speech(self, audio):
        """使用千问大模型进行语音识别 - 修复版"""
        try:
            
            # 获取音频数据
            audio_data = audio.get_wav_data()
            
            if not audio_data or len(audio_data) < 1000:
                print(f"音频数据过小或为空: {len(audio_data) if audio_data else 0} 字节")
                return None
            
            # 使用base64编码音频数据
            base64_audio = base64.b64encode(audio_data).decode("utf-8")
            
            # 构建data URL（参照图片示例的格式）
            audio_data_url = f"data:audio/wav;base64,{base64_audio}"
            
            # 调用千问API（必须使用流式输出）
            completion = self.client.chat.completions.create(
                model=config.MULTIMODAL_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": audio_data_url,
                                    "format": "wav",
                                },
                            },
                            {
                                "type": "text", 
                                "text": "请将这段语音转换为文字"
                            }
                        ]
                    }
                ],
                # 重要：必须设置流式输出为True
                stream=True,
                stream_options={"include_usage": True},
                # 只输出文本，不需要音频输出
                modalities=["text"],  # 只返回文本
                temperature=0.1,
                timeout=30  # 增加超时时间
            )
            
            # 收集流式输出
            full_text = ""
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    if content:
                        full_text += content
            
            if full_text:
                return full_text.strip().lower()
            else:
                print("未收到有效识别结果")
                return None
            
        except Exception as e:
            print(f"千问语音识别失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def analyze_user_intent(self, user_speech, emotion_desc, suggested_music_type):
        """使用千问大模型分析用户意图 - 修正版：用户指令优先级最高"""
        try:
            prompt = f"""请仔细分析用户的语音指令，严格按照以下优先级判断：

    用户说的话："{user_speech}"
    当前用户情绪：{emotion_desc}
    系统建议的音乐类型：{suggested_music_type}

    **优先级规则（从高到低）：**
    1. **用户明确指定类型**：如果用户说了"想听XX的音乐"、"播放XX"、"来点XX"等，优先使用用户指定的类型
    2. **用户接受/拒绝建议**：如果用户说"需要"、"好的"、"可以"，则使用建议类型；如果说"不需要"、"不用"，则不播放音乐
    3. **用户未明确指定**：如果用户只说"要听音乐"但没有指定类型，使用建议类型

    **特别重要：**
    - 用户明确说出的音乐类型优先级最高，必须尊重用户选择
    - 不要用自己的判断覆盖用户的明确意愿
    - 不要假设"用户可能愿意接受建议"，要严格按照用户字面意思

    请以JSON格式输出：
    {{
    "wants_music": true/false,
    "music_type": "具体的音乐类型",
    "reasoning": "简要分析理由（必须说明为什么选择这个类型）"
    }}

    示例分析：
    1. 用户："要听伤感的音乐" 
    分析：{{"wants_music": true, "music_type": "伤感", "reasoning": "用户明确指定要听伤感的音乐"}}

    2. 用户："需要"
    分析：{{"wants_music": true, "music_type": "{suggested_music_type}", "reasoning": "用户接受建议，使用默认类型"}}

    3. 用户："我想听轻松一点的"
    分析：{{"wants_music": true, "music_type": "轻松", "reasoning": "用户明确指定要听轻松的音乐"}}

    4. 用户："不需要"
    分析：{{"wants_music": false, "music_type": "", "reasoning": "用户明确表示不需要音乐"}}
    """
            
            response = self.client.chat.completions.create(
                model=config.MULTIMODAL_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1  # 降低随机性，让回答更确定
            )
            
            result_text = response.choices[0].message.content
            
            # 解析JSON响应
            import json
            try:
                # 清理响应文本，提取JSON部分
                if "```json" in result_text:
                    json_start = result_text.find("```json") + 7
                    json_end = result_text.find("```", json_start)
                    json_str = result_text[json_start:json_end].strip()
                elif "```" in result_text:
                    json_start = result_text.find("```") + 3
                    json_end = result_text.find("```", json_start)
                    json_str = result_text[json_start:json_end].strip()
                else:
                    json_str = result_text.strip()
                
                result = json.loads(json_str)
                
                # 验证结果
                if "wants_music" not in result or "music_type" not in result:
                    print("大模型返回格式不完整，使用回退分析")
                    return self._parse_intent_fallback(user_speech, suggested_music_type)
                    
                return result
                    
            except json.JSONDecodeError as e:
                print(f"JSON解析错误: {e}")
                print(f"模型返回文本: {result_text}")
                return self._parse_intent_fallback(user_speech, suggested_music_type)
                
        except Exception as e:
            print(f"意图分析失败: {e}")
            return self._parse_intent_fallback(user_speech, suggested_music_type)
    
    def _parse_intent_fallback(self, user_speech, suggested_music_type):
        """回退的意图分析方法 - 增强用户指令检测"""
        user_speech_lower = user_speech.lower()
        
        # 1. 先检测用户明确指定的音乐类型
        music_type_patterns = {
            "伤感": ["伤感", "悲伤", "忧郁", "难过", "emo", "伤心的", "伤感的音乐"],
            "动感": ["动感", "激情", "劲爆", "激烈", "摇滚", "动感的音乐", "high的", "嗨的"],
            "舒缓": ["舒缓", "轻松", "放松", "平静", "安静", "轻柔", "舒缓的音乐", "轻音乐", "纯音乐"],
            "快乐": ["快乐", "开心", "愉快", "欢乐", "欢快", "高兴", "快乐的音乐"],
        }
        
        # 检查用户是否明确指定了类型
        specified_type = None
        for music_type, keywords in music_type_patterns.items():
            for keyword in keywords:
                if keyword in user_speech_lower:
                    specified_type = music_type
                    print(f"检测到用户指定类型: {music_type} (关键词: {keyword})")
                    break
            if specified_type:
                break
        
        # 2. 检查肯定/否定
        positive_words = ["需要", "是的", "好的", "可以", "行", "要", "想听", "播放", "来点", "放点", "听音乐"]
        negative_words = ["不需要", "不用", "不想", "不要", "算了", "否", "不", "no", "stop", "别放"]
        
        wants_music = False
        
        # 先检查否定
        for word in negative_words:
            if word in user_speech_lower:
                print(f"用户表示不需要音乐")
                return {"wants_music": False, "music_type": "", "reasoning": "用户明确表示不需要"}
        
        # 再检查肯定
        for word in positive_words:
            if word in user_speech_lower:
                wants_music = True
                print(f"用户表示需要音乐")
                break
        
        # 如果用户说了"要听XX"，即使没有"需要"等词，也认为是需要音乐
        if "要听" in user_speech_lower or "想听" in user_speech_lower:
            wants_music = True
            print(f"用户想听音乐: {user_speech}")
        
        if not wants_music:
            # 如果没有明确表态，但指定了类型，也认为是需要
            if specified_type:
                wants_music = True
            else:
                print(f"未检测到明确需求")
                return {"wants_music": False, "music_type": "", "reasoning": "未检测到明确需求"}
        
        # 确定最终音乐类型
        if specified_type:
            final_type = specified_type
            reasoning = f"用户明确指定要听{final_type}的音乐"
        else:
            final_type = suggested_music_type
            reasoning = f"用户接受建议，使用默认{final_type}类型"
        
        return {
            "wants_music": True,
            "music_type": final_type,
            "reasoning": reasoning
        }
    
    def stop_music(self):
        """停止当前播放的音乐"""
        self._music_playback_id += 1
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
        self.current_music = None
        self.is_playing = False
        print("已停止音乐播放")
    
    def process_music_interaction(self, emotion_desc, emotion_category, fatigue_level):
        """处理主动音乐交互流程"""
        try:
            self.is_listening = True
            
            # 1. 根据情绪和疲劳状态确定询问音频和默认音乐类型
            audio_key, default_music_type, music_folder = self.get_audio_and_music_type(
                emotion_desc, emotion_category, fatigue_level
            )
            
            # 2. 播放询问音频
            if not self.play_local_audio(audio_key):
                print(f"无法播放询问音频: {audio_key}")
                self.is_listening = False
                return False
            
            # 3. 录制用户语音（设置10秒超时）
            audio = self.record_voice_command(timeout=10, phrase_time_limit=5)
            
            # 4. 如果超时未回应（10秒无语音）
            if not audio:
                print("用户10秒未回应，进入用户主动阶段")
                # 播放提示音频（可选）
                self.play_local_audio("timeout_prompt") 
                time.sleep(1)
                self.is_listening = False
                return False 
            
            # 5. 识别语音
            user_speech = self.recognize_speech(audio)
            
            if not user_speech:
                print("无法识别语音，进入用户主动阶段")
                self.play_local_audio("not_understood")
                time.sleep(2)
                self.is_listening = False
                return False
            
            # 6. 分析用户意图
            intent_result = self.analyze_music_response(user_speech, default_music_type)
            
            print(f"音乐回应分析: {intent_result}")
            
            # 7. 根据意图执行操作
            if intent_result.get("accept", False):
                # 用户接受建议
                final_music_type = intent_result.get("music_type", default_music_type)
                final_folder = self._get_folder_by_music_type(final_music_type)
                
                if not final_folder:
                    final_folder = music_folder
                
                # 播放确认音频
                self.play_local_audio("will_play")
                print("用户接受音乐建议，开始播放...")
                time.sleep(1)
                
                # 播放音乐
                music_success = self.play_music_from_folder(final_folder, duration=40)
                
                if not music_success:
                    self.play_local_audio("no_music_found")
                    time.sleep(2)
                    return False
                else:
                    while self.is_playing:
                        time.sleep(0.5)
                    print("音乐播放完成，进入用户主动阶段")
                    return True
                    
            elif intent_result.get("reject", False):
                # 用户拒绝音乐
                print("用户拒绝音乐建议")
                self.play_local_audio("else_need")
                time.sleep(2)
                self.is_listening = False
                return False  
                
            elif intent_result.get("change_type", False):
                # 用户想换类型
                new_type = intent_result.get("music_type", default_music_type)
                print(f"用户想换类型: {new_type}")
                
                # 播放确认
                self.play_local_audio("will_play")
                time.sleep(1)
                
                # 播放新类型的音乐
                final_folder = self._get_folder_by_music_type(new_type)
                music_success = self.play_music_from_folder(final_folder, duration=40)
                
                if not music_success:
                    self.play_local_audio("no_music_found")
                    time.sleep(2)
                    return False
                else:
                    while self.is_playing:
                        time.sleep(0.5)
                    print("音乐播放完成，进入用户主动阶段")
                    return True
            else:
                # 无法理解用户意图
                print("无法理解用户回应，进入用户主动阶段")
                self.play_local_audio("not_understood")
                time.sleep(2)
                self.is_listening = False
                return False
            
        except Exception as e:
            print(f"主动音乐交互失败: {e}")
            self.is_listening = False
            return False
        finally:
            self.is_listening = False

    def analyze_music_response(self, user_speech, default_music_type):
        """分析用户对音乐建议的回应"""
        try:
            prompt = f"""请分析用户对音乐建议的回应，判断用户的意图。

    用户说的话："{user_speech}"
    系统建议的音乐类型：{default_music_type}

    可能的意图：
    1. accept - 用户接受建议（如"好的"、"可以"、"播放吧"、"行"）
    2. reject - 用户拒绝音乐（如"不需要"、"不用了"、"不想听"）
    3. change_type - 用户想换类型（如"换一个"、"想听伤感的"、"来点舒缓的"）

    如果是change_type，请提取用户指定的音乐类型。

    请以JSON格式输出：
    {{
        "accept": true/false,
        "reject": true/false,
        "change_type": true/false,
        "music_type": "用户指定的音乐类型（如果是change_type）",
        "reasoning": "简要分析理由"
    }}

    示例：
    - 用户说"好的"：{{"accept": true, "reject": false, "change_type": false, "music_type": "", "reasoning": "用户接受建议"}}
    - 用户说"不需要"：{{"accept": false, "reject": true, "change_type": false, "music_type": "", "reasoning": "用户拒绝"}}
    - 用户说"我想听舒缓的"：{{"accept": false, "reject": false, "change_type": true, "music_type": "舒缓", "reasoning": "用户指定要听舒缓音乐"}}

    请分析：
    """
            
            response = self.client.chat.completions.create(
                model=config.MULTIMODAL_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            
            result_text = response.choices[0].message.content
            
            # 解析JSON
            try:
                if "```json" in result_text:
                    json_start = result_text.find("```json") + 7
                    json_end = result_text.find("```", json_start)
                    result_text = result_text[json_start:json_end].strip()
                elif "```" in result_text:
                    json_start = result_text.find("```") + 3
                    json_end = result_text.find("```", json_start)
                    result_text = result_text[json_start:json_end].strip()
                
                result = json.loads(result_text)
                
                # 确保所有字段存在
                if "accept" not in result:
                    result["accept"] = False
                if "reject" not in result:
                    result["reject"] = False
                if "change_type" not in result:
                    result["change_type"] = False
                if "music_type" not in result:
                    result["music_type"] = ""
                    
                return result
                
            except json.JSONDecodeError:
                print(f"JSON解析失败: {result_text}")
                return self._music_response_fallback(user_speech, default_music_type)
                
        except Exception as e:
            print(f"音乐回应分析失败: {e}")
            return self._music_response_fallback(user_speech, default_music_type)

    def _music_response_fallback(self, user_speech, default_music_type):
        """音乐回应分析的回退方法"""
        user_speech_lower = user_speech.lower()
        
        # 拒绝关键词
        reject_keywords = ["不需要", "不用", "不想", "不要", "算了", "no", "不"]
        for kw in reject_keywords:
            if kw in user_speech_lower:
                return {"accept": False, "reject": True, "change_type": False, "music_type": ""}
        
        # 接受关键词
        accept_keywords = ["好的", "可以", "行", "播放", "要", "想听", "yes"]
        for kw in accept_keywords:
            if kw in user_speech_lower:
                return {"accept": True, "reject": False, "change_type": False, "music_type": default_music_type}
        
        # 检测音乐类型
        music_types = ["伤感", "动感", "舒缓", "快乐", "安静", "轻音乐", "摇滚"]
        for mtype in music_types:
            if mtype in user_speech_lower:
                return {"accept": False, "reject": False, "change_type": True, "music_type": mtype}
        
        # 默认：无法理解
        return {"accept": False, "reject": False, "change_type": False, "music_type": ""}

    def _handle_else_need(self):
        """处理else_need流程：播放else_need并开启新录音"""
        try:
            self.play_local_audio("else_need")
            print("询问用户其他需要")

            # 等待else_need播放完成 (2秒)
            time.sleep(2)
            
            # 开启新的录音
            audio = self.record_voice_command(timeout=10, phrase_time_limit=5)
            
            if audio:
                # 对新录音的处理逻辑
                user_speech = self.recognize_speech(audio)
                if user_speech:
                    print(f"新录音识别结果: {user_speech}")

                    # 识别外出相关指令
                    if self._is_outdoor_command(user_speech):
                        print("检测到外出指令，开始天气提醒")
                        weather_success = self._handle_weather_reminder()
                        if hasattr(self, 'main_app') and self.main_app and self.main_app.current_schedule:
                            success = self.play_schedule_reminder(self.main_app.current_schedule)

                            if success:
                                print("日程提醒播放成功")
                            else:
                                print("日程提醒播放失败")
                        else:
                            print("没有日程需要提醒")
                    
                        return True
                    # 识别拒绝/不需要指令
                    elif self._is_negative_response(user_speech):
                        print("用户表示不需要其他帮助")
                        time.sleep(1)
                        return True
                    else:
                        print("未识别到明确指令")
                        # 播放未理解提示
                        self.play_local_audio("not_understood")
                        time.sleep(2)
                        # 可以再次询问或结束
                        return True
                else:
                    print("新录音识别失败")
                    self.play_local_audio("not_understood")
                    time.sleep(2)
                    return True
            else:
                print("未检测到新录音")
                return True
            
            self.is_listening = False
            return True
            
        except Exception as e:
            print(f"else_need流程失败: {e}")
            self.is_listening = False
            return False
        finally:
            self.is_listening = False

    def _is_outdoor_command(self, text):
        """判断是否为外出相关指令"""
        outdoor_keywords = [
            "出门", "外出", "出去", "走了", "离开", "要出门", "要出去",
            "出去一下", "出门了", "外出了", "我要出门", "我要出去",
            "准备出门", "准备外出", "打算出门", "出门提醒", "外出提醒"
        ]
        
        text_lower = text.lower()
        for keyword in outdoor_keywords:
            if keyword in text_lower:
                return True
        return False

    def _is_negative_response(self, text):
        """判断是否为否定/拒绝回应"""
        negative_keywords = [
            "没有", "不用", "不需要", "不必", "不用了", "不需要了",
            "没有了", "没事", "没什么", "算了", "不要", "不用麻烦",
            "no", "not", "不用了谢谢", "不需要谢谢"
        ]
        
        text_lower = text.lower()
        for keyword in negative_keywords:
            if keyword in text_lower:
                return True
        return False
        
    def _get_folder_by_music_type(self, music_type):
        """根据音乐类型返回对应的文件夹"""
        type_to_folder = {
            "动感": "Music1",
            "快乐": "Music1",
            "振奋": "Music1",
            "欢快": "Music1",
            "积极": "Music1",
            "舒缓": "Music2",
            "放松": "Music2",
            "平静": "Music2",
            "伤感": "Music3",
            "悲伤": "Music3",
            "忧郁": "Music3",
            "低落": "Music3"
        }
        
        # 检查完全匹配
        if music_type in type_to_folder:
            return type_to_folder[music_type]
        
        # 检查部分匹配
        for key in type_to_folder:
            if key in music_type or music_type in key:
                return type_to_folder[key]
        
        # 默认返回Music1
        return "Music1"

    def play_music_from_folder(self, folder_name, duration=40):
        """从指定文件夹播放音乐"""
        try:
            # 构建完整路径
            folder_path = os.path.join("audio", folder_name)
            
            if not os.path.exists(folder_path):
                print(f"音乐文件夹不存在: {folder_path}")
                return False
            
            # 获取文件夹中所有MP3文件
            import glob
            music_files = glob.glob(os.path.join(folder_path, "*.mp3")) + \
                        glob.glob(os.path.join(folder_path, "*.MP3"))
            
            if not music_files:
                print(f"文件夹 {folder_name} 中没有找到音乐文件")
                return False
            
            # 随机选择一首音乐
            import random
            selected_music = random.choice(music_files)
            self.current_music = selected_music
            
            print(f"正在播放音乐: {os.path.basename(selected_music)} ")
            
            # 播放音乐
            self._music_playback_id += 1
            playback_id = self._music_playback_id
            self.is_playing = True
            self.current_music = selected_music
            pygame.mixer.music.load(selected_music)
            pygame.mixer.music.play()
            
            # 创建新线程等待音乐播放结束（不阻塞主流程）
            def wait_for_music_end():
                # 循环检查播放状态
                while pygame.mixer.music.get_busy():
                    time.sleep(0.5)  # 每0.5秒检查一次，减少CPU占用
                
                # Ignore a waiter belonging to an interrupted/replaced track.
                if playback_id == self._music_playback_id:
                    print("音乐播放结束")
                    self.is_playing = False
                    self.current_music = None
            
            # 启动等待线程
            wait_thread = threading.Thread(target=wait_for_music_end, daemon=True)
            wait_thread.start()
            
            return True
            
        except Exception as e:
            print(f"播放音乐失败: {e}")
            self.is_playing = False
            return False
        
    def _handle_weather_reminder(self):
        """处理外出天气提醒 - 使用真实天气数据"""
        try:
            
            # 检查是否有realtime_info实例
            if not self.realtime_info:
                print("没有RealtimeInfoManager实例")
                return False
            
            # 直接获取存储的详细天气数据
            detailed_weather = self.realtime_info.get_detailed_weather()
            
            if not detailed_weather:
                print("获取存储的天气数据失败")
                return False
            
            # 检查数据的新鲜度（是否10分钟内的数据）
            if hasattr(self.realtime_info, 'last_weather_update'):
                data_age = time.time() - self.realtime_info.last_weather_update
                if data_age > 600:  # 超过10分钟
                    print(f"天气数据较旧 ({int(data_age/60)}分钟前)")
            
            # 使用千问大模型生成外出建议
            advice = self.generate_outdoor_advice(detailed_weather)
            
            if not advice:
                print("生成外出建议失败")
                return False
            
            print(f"生成外出建议: {advice}")
            
            # 生成并播放语音
            success = self.generate_and_play_advice_voice(advice)
            
            return success
            
        except Exception as e:
            print(f"外出提醒处理失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _get_real_weather_data(self, weather_manager):
        """从RealtimeInfoManager获取真实的天气数据 - 修复版"""
        try:
            print(f"从RealtimeInfoManager获取天气数据...")
            
            # 方法1：直接调用get_detailed_weather()方法
            # 这是最好的方法，因为它返回完整的实时数据
            try:
                detailed_info = weather_manager.get_detailed_weather()
                
                if detailed_info and isinstance(detailed_info, dict):
                    print(f"成功获取详细天气信息")
                    
                    # 确保所有必要字段都存在
                    temp = detailed_info.get('temp', '20')
                    feels_like = detailed_info.get('feelsLike', temp)
                    humidity = detailed_info.get('humidity', '60%')
                    wind = detailed_info.get('wind', '微风 2-3级')
                    city = detailed_info.get('city', getattr(weather_manager, 'city_name', '上海'))
                    weather_desc = detailed_info.get('weather', '晴')
                    
                    return {
                        "city": city,
                        "weather": weather_desc,
                        "temp": temp,
                        "feelsLike": feels_like,
                        "humidity": humidity,
                        "wind": wind,
                        "is_real_data": True,
                        "is_fallback": False,
                        "advice_time": detailed_info.get('advice_time', time.strftime("%H:%M", time.localtime()))
                    }
            except Exception as e:
                print(f"调用get_detailed_weather失败: {e}")
            
            # 方法2：获取显示信息
            try:
                display_info = weather_manager.get_display_info()
                weather_text = display_info.get("weather", "")
                
                if weather_text and weather_text != "天气获取中..." and "..." not in weather_text:
                    print(f"从显示信息获取: {weather_text}")
                    
                    # 解析天气文本，格式如："多云 25℃"
                    import re
                    match = re.match(r"([^\d]+)\s*([\d.-]+)℃", weather_text)
                    
                    if match:
                        weather_desc = match.group(1).strip()
                        temperature = match.group(2).strip()
                        
                        city = getattr(weather_manager, 'city_name', '上海')
                        
                        return {
                            "city": city,
                            "weather": weather_desc,
                            "temp": temperature,
                            "feelsLike": str(int(float(temperature)) + 2) if temperature.replace('.', '', 1).isdigit() else "22",
                            "humidity": "60%",  # 估计值
                            "wind": "微风 2-3级",  # 估计值
                            "is_real_data": True,
                            "is_fallback": False,
                            "advice_time": time.strftime("%H:%M", time.localtime())
                        }
            except Exception as e:
                print(f"获取显示信息失败: {e}")
            
            # 方法3：访问内部属性（如果有）
            try:
                # 检查是否有最新的天气数据
                if hasattr(weather_manager, 'current_weather') and weather_manager.current_weather:
                    weather_text = weather_manager.current_weather
                    
                    if weather_text and weather_text != "天气获取中..." and "..." not in weather_text:
                        print(f"从内部属性获取: {weather_text}")
                        
                        import re
                        match = re.match(r"([^\d]+)\s*([\d.-]+)℃", weather_text)
                        
                        if match:
                            weather_desc = match.group(1).strip()
                            temperature = match.group(2).strip()
                            
                            city = getattr(weather_manager, 'city_name', '上海')
                            
                            return {
                                "city": city,
                                "weather": weather_desc,
                                "temp": temperature,
                                "feelsLike": str(int(float(temperature)) + 2) if temperature.replace('.', '', 1).isdigit() else "22",
                                "humidity": "60%",
                                "wind": "微风 2-3级",
                                "is_real_data": True,
                                "is_fallback": False,
                                "advice_time": time.strftime("%H:%M", time.localtime())
                            }
            except Exception as e:
                print(f"访问内部属性失败: {e}")
            
            # 如果以上都失败，使用默认数据但标记为回退
            print("无法获取实时天气，使用回退数据")
            return self._get_fallback_weather_data(getattr(weather_manager, 'city_name', '上海'))
            
        except Exception as e:
            print(f"获取真实天气数据失败: {e}")
            import traceback
            traceback.print_exc()
            return self._get_fallback_weather_data(getattr(weather_manager, 'city_name', '上海'))
    
    def _get_fallback_weather_data(self, city_name):
        """获取回退天气数据"""
        return {
            "city": city_name,
            "weather": "晴",
            "temp": "20",
            "feelsLike": "22",
            "humidity": "60%",
            "wind": "微风 2-3级",
            "is_real_data": False,
            "is_fallback": True,
            "advice_time": time.strftime("%H:%M", time.localtime())
        }

    def generate_outdoor_advice(self, weather_data):
        """使用千问大模型生成外出建议 - 优化版"""
        try:
            # 从weather_data中提取信息
            city = weather_data.get('city', '当前城市')
            weather_desc = weather_data.get('weather', '晴')
            temperature = weather_data.get('temp', '20')
            feels_like = weather_data.get('feelsLike', temperature)
            wind_info = weather_data.get('wind', '微风 2-3级')
            humidity = weather_data.get('humidity', '60%')
            pressure = weather_data.get('pressure', '1013 hPa')
            visibility = weather_data.get('vis', '10 km')
            
            current_time = time.strftime("%H:%M")
            
            # 解析具体的天气条件
            is_rainy = any(word in weather_desc for word in ['雨', '雷', '阵雨', '暴雨', '小雨', '中雨', '大雨'])
            is_snowy = any(word in weather_desc for word in ['雪', '冰雹', '冻雨'])
            is_foggy = any(word in weather_desc for word in ['雾', '霾', '尘', '沙'])
            is_windy = any(word in wind_info for word in ['4级', '5级', '6级', '7级', '8级', '9级', '大风', '强风'])
            
            # 解析温度数值
            try:
                temp_num = float(temperature)
                feels_num = float(feels_like)
                
                if temp_num < 0:
                    temp_level = "严寒"
                elif temp_num < 10:
                    temp_level = "寒冷"
                elif temp_num < 20:
                    temp_level = "凉爽"
                elif temp_num < 30:
                    temp_level = "舒适"
                elif temp_num < 35:
                    temp_level = "炎热"
                else:
                    temp_level = "酷热"
            except:
                temp_level = "舒适"
            
            prompt = f"""请根据以下天气信息，生成一段简短贴心的外出提醒（1-2句话，15-25字）：

城市：{city}
天气：{weather_desc}
温度：{temperature}℃（{temp_level}）
体感温度：{feels_like}℃
风力：{wind_info}
湿度：{humidity}
当前时间：{current_time}

**具体要求：**
1. 语气亲切自然，像朋友一样提醒
2. 根据具体天气给出针对性建议：
   {"- 有雨雪天气，提醒带雨具" if is_rainy or is_snowy else ""}
   {"- 有雾霾沙尘，提醒注意防护" if is_foggy else ""}
   {"- 风力较大，提醒注意防风" if is_windy else ""}
   {"- 温度较低，提醒多穿衣物" if temp_level in ["严寒", "寒冷"] else ""}
   {"- 温度较高，提醒防暑防晒" if temp_level in ["炎热", "酷热"] else ""}
3. 不要提及数据来源，直接输出提醒语句

**示例：**
- "外面有点冷，记得多穿点衣服再出门"
- "今天有雨，出门记得带伞"
- "风比较大，出门注意防风"

请生成："""

            response = self.client.chat.completions.create(
                model=config.MULTIMODAL_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=80
            )
            
            advice_text = response.choices[0].message.content.strip()
            
            # 清理文本
            advice_text = advice_text.replace('"', '').replace("'", "")
            if advice_text.startswith('提醒：'):
                advice_text = advice_text[3:]
            
            return advice_text
            
        except Exception as e:
            print(f"生成外出建议失败: {e}")
            # 生成一个简单的默认建议
            return f"根据当前天气，建议您出门前做好相应准备。"

    def generate_and_play_advice_voice(self, advice_text):
        """完全复用tts_service的代码来生成语音"""
        try:
            
            prompt = f"请朗读这句话，不要添加任何其他内容：'{advice_text}'"
            
            completion = self.client.chat.completions.create(
                model=config.TTS_CONFIG["model"],
                messages=[{"role": "user", "content": prompt}],
                modalities=["text", "audio"],
                audio={"voice": config.TTS_CONFIG["voice"], "format": "wav"},
                stream=True,
                stream_options={"include_usage": True},
            )
            
            # 处理流式响应
            audio_base64_string = ""
            
            for chunk in completion:
                # 收集音频部分
                if (chunk.choices and 
                    hasattr(chunk.choices[0].delta, "audio") and 
                    chunk.choices[0].delta.audio):
                    audio_data = chunk.choices[0].delta.audio.get("data", "")
                    if audio_data:
                        audio_base64_string += audio_data
            
            if audio_base64_string:
                # 解码并播放生成的语音数据
                import base64
                import numpy as np
                import soundfile as sf
                import io
                import uuid
                import os
                
                wav_bytes = base64.b64decode(audio_base64_string)
                audio_np = np.frombuffer(wav_bytes, dtype=np.int16)
                
                # 方法1：尝试内存播放
                try:
                    audio_stream = io.BytesIO()
                    sf.write(audio_stream, audio_np, samplerate=24000, format='WAV')
                    audio_stream.seek(0)
                    
                    pygame.mixer.music.load(audio_stream)
                    pygame.mixer.music.play()
                    print("播放外出建议语音...")
                    
                    # 等待播放完成
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    
                    return True
                except Exception as memory_error:
                    print(f"内存播放失败，回退到文件: {memory_error}")
                    
                    # 内存播放失败时回退到临时文件播放
                    temp_file = f"temp_advice_{uuid.uuid4().hex[:8]}.wav"
                    sf.write(temp_file, audio_np, samplerate=24000)
                    
                    pygame.mixer.music.load(temp_file)
                    pygame.mixer.music.play()
                    print("播放外出建议语音...")
                    
                    # 等待播放完成
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    
                    # 重要：在确保播放完成后才删除文件
                    # 等待一小段时间确保文件已释放
                    time.sleep(0.5)
                    if os.path.exists(temp_file):
                        try:
                            os.remove(temp_file)
                        except:
                            print(f"无法删除临时文件: {temp_file}")
                            # 可以忽略，系统会清理
                    
                    return True
            
            return False
            
        except Exception as e:
            print(f"语音生成失败: {e}")
            import traceback
            traceback.print_exc()
            return False
        
    def play_schedule_reminder(self, schedule):
        """播放日程提醒语音（复用现有语音生成方法）"""
        try:
            if not schedule:
                return False
            
            schedule_time = schedule.get('time', '')
            schedule_content = schedule.get('content', '')
            
            if not schedule_time or not schedule_content:
                print("日程信息不全，跳过提醒")
                return False
            
            # 生成提醒文本
            reminder_text = f"提醒一下，您{schedule_time}有{schedule_content}，请注意时间安排。"
            
            # 直接复用现有的 generate_and_play_advice_voice 方法
            print(f"播放日程提醒: {reminder_text}")
            return self.generate_and_play_advice_voice(reminder_text)
            
        except Exception as e:
            print(f"播放日程提醒失败: {e}")
            return False

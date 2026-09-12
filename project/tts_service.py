import base64
import numpy as np
import soundfile as sf
import io
import pygame
import threading
import time
import os
import uuid
from openai import OpenAI
import config

class TTSService:
    """智能语音合成服务 - 使用Qwen-Omni生成动态问候语并播放"""
    
    def __init__(self, api_key):
        # 初始化OpenAI客户端（用于DashScope API）
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        
        # 初始化Pygame音频
        pygame.mixer.init(frequency=24000, size=-16, channels=1)
        
        # 播放状态控制
        self.is_playing = False
        
        # 音频配置
        self.sample_rate = 24000

        # 问候历史记录
        self.greeting_history = []
        self.max_history = 3  # 记住最近3次问候
    
    def is_busy(self):
        """检查是否正在播放语音"""
        return self.is_playing
        
    def generate_greeting_prompt(self, current_time, current_weather, emotion_desc, fatigue_level):
        """生成问候语提示词 - 增强版，考虑情绪状态和避免重复"""
        
        # 1. 根据情绪状态选择语气和内容
        emotion_lower = emotion_desc.lower()
        fatigue_lower = fatigue_level.lower()
        
        # 语气选择
        if any(word in emotion_lower for word in ["愤怒", "生气", "恼怒", "怒视", "暴怒"]):
            mood_tone = "温和安抚的"
            special_advice = "如果有什么困扰，可以尝试深呼吸或者暂时离开一会儿。"
            greeting_style = "安抚"
        elif any(word in emotion_lower for word in ["悲伤", "难过", "忧郁", "沮丧", "失落", "痛哭"]):
            mood_tone = "关怀体贴的"
            special_advice = "不开心的时候，做些喜欢的事情调节一下心情吧。"
            greeting_style = "关怀"
        elif any(word in emotion_lower for word in ["痛苦", "疼痛", "难受", "不适"]):
            mood_tone = "温柔关心的"
            special_advice = "身体不舒服的话要注意休息，照顾好自己最重要。"
            greeting_style = "关心"
        elif any(word in emotion_lower for word in ["厌恶", "反感", "讨厌", "恶心"]):
            mood_tone = "轻松转移注意力的"
            special_advice = "换个环境或者想想开心的事情可能会好一些。"
            greeting_style = "转移"
        elif "疲惫" in fatigue_lower or "疲倦" in emotion_lower:
            mood_tone = "温柔建议的"
            special_advice = "适当休息很重要，劳逸结合才能保持好状态。"
            greeting_style = "建议"
        elif any(word in emotion_lower for word in ["开心", "快乐", "喜悦", "愉快", "高兴"]):
            mood_tone = "欢快活泼的"
            special_advice = "保持这份好心情，今天一定会很顺利！"
            greeting_style = "鼓励"
        else:
            mood_tone = "温暖鼓励的"
            special_advice = ""
            greeting_style = "日常"
        
        # 2. 处理天气信息（避免使用默认值）
        if "晴朗" in current_weather and ("失败" in current_weather or "默认" in current_weather):
            weather_desc = "天气不错"
        else:
            weather_desc = f"天气是{current_weather}"
        
        # 3. 获取当前精确时间（增加变化性）
        try:
            from datetime import datetime
            exact_time = datetime.now().strftime("%H:%M:%S")
            hour = int(exact_time.split(":")[0])
            
            # 根据时间段调整问候
            if 5 <= hour < 9:
                time_greeting = "早上好"
            elif 9 <= hour < 12:
                time_greeting = "上午好"
            elif 12 <= hour < 14:
                time_greeting = "中午好"
            elif 14 <= hour < 18:
                time_greeting = "下午好"
            elif 18 <= hour < 22:
                time_greeting = "晚上好"
            else:
                time_greeting = "你好"
        except:
            time_greeting = "你好"
            exact_time = current_time
        
        # 4. 构建提示词
        prompt = f"""请生成一句{mood_tone}问候语，自然地融合以下信息：

    时间：{current_time}（现在是{exact_time}）
    天气：{weather_desc}
    用户状态：{emotion_desc}，{fatigue_level}

    具体要求：
    1. 语气像朋友一样自然，不要机械地复述信息
    2. 长度15-25个字，简短温馨
    3. 根据{greeting_style}风格调整内容
    4. 直接输出问候语，不要加引号或任何说明文字
    5. 结合当前时间段：{time_greeting}
    6. 表达要多样化，避免固定句式

    {special_advice if special_advice else ""}

    优秀示例（根据不同情况）：
    - 轻松风格："十点多啦，阳光暖暖的，看你精神不错，继续保持这份好状态！"
    - 关怀风格："感觉你有点累呢，正好阳光不错，休息会儿让眼睛也放松下吧"
    - 安抚风格："深呼吸一下，窗外阳光正好，让心情也晒晒太阳"
    - 鼓励风格："状态很棒！趁着好天气，今天一定会有好收获"

    请避免这些常见句式：
    1. "现在时间是X点X分"
    2. "当前天气是XX"
    3. "检测到您XX"
    4. "系统建议您XX"
    """
        
        # 5. 避免历史重复（考虑最近3条）
        if self.greeting_history:
            # 分析历史记录的关键特征
            recent_history = self.greeting_history[-min(3, len(self.greeting_history)):]
            
            # 提取避免重复的关键点
            avoid_points = []
            for greeting in recent_history:
                # 避免相同的时间表述
                if current_time in greeting:
                    avoid_points.append("相同的时间表述")
                
                # 避免相同的开头
                first_5_chars = greeting[:5]
                avoid_points.append(f"以'{first_5_chars}'开头")
                
                # 避免相同的结尾
                last_5_chars = greeting[-5:] if len(greeting) >= 5 else greeting
                avoid_points.append(f"以'{last_5_chars}'结尾")
            
            # 去重
            avoid_points = list(set(avoid_points))
            
            if avoid_points:
                prompt += f"\n\n特别要求：请避免以下表达方式 - {', '.join(avoid_points)}"
            
            # 添加完整的历史避免
            if len(recent_history) > 0:
                history_text = "，".join(recent_history)
                prompt += f"\n\n历史问候语（请避免雷同）：{history_text}"
        
        # 6. 添加一些随机元素增加变化
        import random
        variations = [
            "可以稍微幽默一点",
            "可以带点诗意",
            "可以用更亲切的口语",
            "可以引用常见的安慰话语",
            "可以结合季节特点"
        ]
        
        if random.random() > 0.7:  # 30%概率添加随机要求
            prompt += f"\n\n{random.choice(variations)}"
        
        return prompt
    
    def generate_and_play_greeting(self, current_time, current_weather, emotion_desc, fatigue_level):
        """生成并播放问候语"""
        try:
            # 只检查是否正在播放
            if self.is_playing:
                print("语音服务繁忙，跳过")
                return False
            
            print(f"开始生成智能问候...")
            
            # 生成提示词
            prompt = self.generate_greeting_prompt(current_time, current_weather, emotion_desc, fatigue_level)
            
            self.is_playing = True
            
            # 启动语音生成线程
            thread = threading.Thread(target=self._synthesize_thread, args=(prompt,))
            thread.daemon = True
            thread.start()
            
            return True
            
        except Exception as e:
            print(f"语音生成失败: {e}")
            self.is_playing = False
            return False
    
    def _synthesize_thread(self, prompt):
        """语音合成的线程函数"""
        try:
            print("调用Qwen-Omni生成语音...")
            
            # 调用DashScope API（流式）
            completion = self.client.chat.completions.create(
                model=config.TTS_CONFIG["model"],
                messages=[{"role": "user", "content": prompt}],
                modalities=["text", "audio"],
                audio={"voice": config.TTS_CONFIG["voice"], "format": "wav"},
                stream=True,
                stream_options={"include_usage": True},
            )
            
            # 处理流式响应
            full_text = ""
            audio_base64_string = ""
            
            for chunk in completion:
                # 处理文本部分
                if chunk.choices and chunk.choices[0].delta.content:
                    text_content = chunk.choices[0].delta.content
                    print(text_content, end="")
                    full_text += text_content
                
                # 收集音频部分
                if (chunk.choices and 
                    hasattr(chunk.choices[0].delta, "audio") and 
                    chunk.choices[0].delta.audio):
                    audio_data = chunk.choices[0].delta.audio.get("data", "")
                    if audio_data:
                        audio_base64_string += audio_data
            
            print()  # 换行

            # 记录问候语到历史
            if full_text:
                self.greeting_history.append(full_text)
                if len(self.greeting_history) > self.max_history:
                    self.greeting_history.pop(0)
                print(f"已记录问候语（历史{len(self.greeting_history)}条）")
            
            # 如果有音频数据，解码并播放
            if audio_base64_string:
                wav_bytes = base64.b64decode(audio_base64_string)
                
                # 将音频数据转换为numpy数组
                audio_np = np.frombuffer(wav_bytes, dtype=np.int16)
                
                # 使用唯一文件名避免冲突
                temp_file = f"temp_greeting_{uuid.uuid4().hex[:8]}.wav"
                sf.write(temp_file, audio_np, samplerate=24000)
                
                # 使用内存流播放，避免文件锁定
                try:
                    # 创建内存音频流
                    audio_stream = io.BytesIO()
                    sf.write(audio_stream, audio_np, samplerate=24000, format='WAV')
                    audio_stream.seek(0)
                    
                    # 从内存加载并播放
                    pygame.mixer.music.load(audio_stream)
                    pygame.mixer.music.play()
                    
                    print("播放问候语音频...")
                    
                    # 等待播放完成
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    
                    # 播放完成后清理临时文件
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                        
                except Exception as e:
                    print(f"内存播放失败，尝试文件播放: {e}")
                    # 回退到文件播放
                    pygame.mixer.music.load(temp_file)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    
                    # 播放完成后清理临时文件
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                        
        except Exception as e:
            print(f"语音合成失败: {e}")
        finally:
            self.is_playing = False

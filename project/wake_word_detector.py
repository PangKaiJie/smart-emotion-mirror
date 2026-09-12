import queue
import sys
import json
import threading
import time
import sounddevice as sd
import vosk
import numpy as np
import re
import os

class WakeWordDetector:
    """离线唤醒词检测器，监听"你好小芊"等唤醒词"""
    
    def __init__(self, model_path="vosk-model-small-cn-0.22", wake_words=None):
        """
        初始化唤醒词检测器
        
        Args:
            model_path: Vosk模型路径
            wake_words: 唤醒词列表，默认为["你好小芊"]
        """
        if wake_words is None:
            wake_words = [
                "你好小芊", "你好小千", "你好小倩", "你好小钱", "你好小茜", "你好小仙",
                "您好小芊", "您好小千", "您好小倩", "您好小钱", "您好小茜", "您好小仙",
                "小芊你好", "小千你好", "小倩你好", "小钱你好", "小茜你好", "小仙你好",
                "小芊您好", "小千您好", "小倩您好", "小钱您好", "小茜您好", "小仙您好",
                "小芊小芊", "小千小千", "小倩小倩", "小钱小钱", "小茜小茜", "小仙小仙",
                "小芊", "小千", "小倩", "小钱", "小茜", "小仙",
                # 宽松唤醒词：优先保证测试和实际使用时能唤醒。
                "你好", "您好", "嗨", "嘿", "海",
            ]
            
        self.wake_words = wake_words
        self.sample_rate = 16000
        self.block_size = 3200  # 200ms，降低唤醒延迟
        self.device = None  # 使用默认麦克风
        
        # 音频队列
        self.audio_queue = queue.Queue()
        
        # 状态控制
        self.is_listening = False
        self.detected = threading.Event()
        self.running = False
        self._last_partial_text = ""
        
        # 加载Vosk模型
        try:
            print(f"加载唤醒词模型: {model_path}")
            self.model = vosk.Model(model_path)
            self.recognizer = vosk.KaldiRecognizer(self.model, self.sample_rate)
            self.recognizer.SetWords(False)  # 不需要单词级结果，提高速度
            print("唤醒词模型加载成功")
        except Exception as e:
            print(f"唤醒词模型加载失败: {e}")
            print("请确保已下载Vosk中文模型并解压到项目目录")
            sys.exit(1)
    
    def audio_callback(self, indata, frames, time, status):
        """音频数据回调函数，将数据放入队列"""
        if status:
            print(f"音频输入状态: {status}", file=sys.stderr)
        # 将numpy数组转换为bytes并放入队列
        self.audio_queue.put(bytes(indata))
    
    def start_listening(self):
        """开始监听唤醒词（非阻塞）"""
        if self.is_listening:
            return
        
        self.is_listening = True
        self.detected.clear()
        self._last_partial_text = ""
        
        # 启动音频输入流
        self.stream = sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            device=self.device,
            dtype='int16',
            channels=1,
            callback=self.audio_callback
        )
        self.stream.start()
        
        # 启动处理线程
        self.running = True
        self.process_thread = threading.Thread(target=self._process_audio_loop, daemon=True)
        self.process_thread.start()
        
        print("唤醒词监听已启动，请说'你好小芊'...")
    
    def stop_listening(self):
        """停止监听"""
        self.running = False
        self.is_listening = False
        
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        
        # 清空队列
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
        
        print("唤醒词监听已停止")
    
    def _process_audio_loop(self):
        """处理音频数据的循环（在独立线程中运行）"""
        import numpy as np
        
        # 音量阈值，只有超过此值的音频才进行处理
        VOLUME_THRESHOLD = int(os.getenv("SMART_MIRROR_WAKE_VOLUME_THRESHOLD", "250"))
        
        while self.running:
            try:
                # 从队列获取音频数据，超时1秒
                data = self.audio_queue.get(timeout=1)
                
                # 计算音量
                audio_array = np.frombuffer(data, dtype=np.int16)
                if len(audio_array) > 0:
                    volume = np.abs(audio_array).mean()
                    
                    # 只有音量超过阈值才处理
                    if volume > VOLUME_THRESHOLD:
                        
                        # 使用Vosk识别器处理音频
                        if self.recognizer.AcceptWaveform(data):
                            # 获取识别结果
                            result = json.loads(self.recognizer.Result())
                            text = result.get("text", "")

                            if text:
                                print(f"[唤醒识别] {text}")
                            
                            # 检查是否包含唤醒词
                            if text and self._check_wake_word(text):
                                print(f"检测到唤醒词: '{text}'")
                                self.detected.set()
                        else:
                            # 部分结果（实时识别）
                            partial = json.loads(self.recognizer.PartialResult())
                            partial_text = partial.get("partial", "")

                            if partial_text and partial_text != self._last_partial_text:
                                print(f"[唤醒识别中] {partial_text}")
                                self._last_partial_text = partial_text
                            
                            # 如果部分结果已经包含唤醒词，也可以触发
                            if partial_text and self._check_wake_word(partial_text):
                                print(f"检测到唤醒词: '{partial_text}'")
                                self.detected.set()
                    else:
                        pass
                        
            except queue.Empty:
                continue
            except Exception as e:
                print(f"音频处理错误: {e}")
                continue
    
    def _check_wake_word(self, text):
        """检查文本是否包含唤醒词（允许任意数量的空白字符干扰）"""
        text_lower = text.lower()
        for word in self.wake_words:
            # 构建正则：每个字符间允许0个或多个空白字符
            # 例如 "你好小芊" -> r'你\s*好\s*小\s*芊'
            pattern = r'\s*'.join(re.escape(char) for char in word)
            if re.search(pattern, text_lower):
                return True
        return False
    
    def wait_for_wake_word(self, timeout=None):
        """
        等待唤醒词被检测到
        
        Args:
            timeout: 超时时间（秒），None表示无限等待
            
        Returns:
            bool: 是否检测到唤醒词
        """
        return self.detected.wait(timeout)
    
    def is_detected(self):
        """检查是否已检测到唤醒词"""
        return self.detected.is_set()
    
    def reset_detection(self):
        """重置检测状态"""
        self.detected.clear()


# 本地调试入口
if __name__ == "__main__":
    print("测试唤醒词检测器...")
    detector = WakeWordDetector()
    
    try:
        detector.start_listening()
        print("请在5秒内说'你好小芊'...")
        
        if detector.wait_for_wake_word(timeout=5):
            print("唤醒成功！")
        else:
            print("等待超时")
            
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        detector.stop_listening()

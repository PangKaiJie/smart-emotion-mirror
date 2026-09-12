import os
import base64
import json
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from openai import OpenAI
import config
from tts_service import TTSService

class ExpressionAnalyzer:
    def __init__(self, api_key):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        
        # 加载中文字体
        self.font = self.load_chinese_font()
        
        # 分析结果
        self.latest_result = None
        self.is_analyzing = False
        
        # 分析统计
        self.analysis_count = 0
        self.success_count = 0
        
        # Haar级联分类器人脸检测器
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # 当前检测到的人脸位置
        self.current_face_rect = None
        
        # 锁定的人脸位置（用于显示结果）
        self.locked_face_rect = None
        
        # 智能语音问候服务
        self.tts_service = TTSService(api_key)
        
        # 情绪分类定义
        self.emotion_categories = {
            "积极": ["快乐", "开心", "喜悦", "愉快", "微笑", "高兴", "欢乐", "兴奋", "满意", "幸福", "大笑", "笑嘻嘻", "笑眯眯", "笑容", "欢笑", "喜笑颜开", "眉开眼笑", "笑逐颜开", "满面春风", "兴高采烈"],
            "平静": ["平静", "中性", "正常", "冷静", "镇定", "放松", "自然", "安宁", "平和", "稳定"],
            "专注": ["专注", "认真", "思考", "投入", "专注", "沉思", "思考", "聚精会神"],
            "疲惫": ["疲惫", "疲倦", "困倦", "劳累", "无精打采", "倦怠", "困乏", "昏沉"],
            "低落": ["悲伤", "难过", "忧郁", "沮丧", "失落", "消沉", "郁闷", "伤心", "悲哀", "痛哭"],
            "愤怒": ["愤怒", "生气", "恼怒", "发怒", "气愤", "怒视", "愤怒", "愤怒", "愤慨"],
            "痛苦": ["痛苦", "疼痛", "难受", "不适", "煎熬", "折磨", "苦痛", "剧痛"],
            "厌恶": ["厌恶", "反感", "讨厌", "嫌弃", "恶心", "憎恶", "鄙夷"]
        }
        
        # 负面情绪检测增强
        self.negative_keywords_strong = [
            # 强烈负面
            "痛哭", "泪流满面", "大哭", "抽泣", "啜泣", "嚎啕大哭",
            "愤怒", "怒视", "怒目", "怒容", "暴怒", "发怒",
            "痛苦", "剧痛", "疼痛", "煎熬", "折磨",
            "厌恶", "恶心", "呕吐", "鄙夷",
            # 中度负面
            "皱眉", "眉头紧锁", "紧锁眉头", "眉头紧皱",
            "撇嘴", "嘴角下拉", "嘴角下垂",
            "泪眼", "含泪", "眼圈发红",
            "咬牙", "咬紧牙关",
            # 肢体语言
            "双手抱头", "捂脸", "掩面", "低头", "垂头丧气"
        ]
        
        # 视觉特征增强检测
        self.visual_cues = {
            "悲伤": ["眼角下垂", "嘴角下垂", "眉头紧锁", "眼泪", "眼圈红"],
            "愤怒": ["眉头紧锁", "瞪眼", "鼻孔张大", "咬紧牙关", "脸色发红"],
            "痛苦": ["眉头紧锁", "眼睛紧闭", "咬紧牙关", "面部扭曲", "出汗"],
            "厌恶": ["鼻子皱起", "上唇上提", "眯眼", "转头", "撇嘴"]
        }
        
        # 上次识别的负面情绪强度（用于跟踪）
        self.last_negative_intensity = 0
        
        # 状态颜色映射
        self.state_colors = {
        # 积极情绪 - 暖色调
        "活力充沛": (0, 255, 0),        # 亮绿色 - 充满活力
        "精神饱满": (100, 255, 100),    # 浅绿色 - 状态良好
        "心情愉悦": (255, 215, 0),      # 金色 - 开心愉悦
        "愉悦但疲惫": (255, 165, 0),    # 橙色 - 开心但累
        "微笑状态": (255, 200, 100),    # 淡橙色 - 微笑
        "大笑状态": (255, 140, 0),      # 深橙色 - 大笑
        
        # 中性情绪 - 中性色调
        "状态平稳": (180, 180, 200),    # 淡蓝灰 - 平稳
        "平静": (200, 220, 240),        # 淡蓝色 - 平静
        "专注投入": (100, 150, 255),    # 淡蓝色 - 专注
        
        # 轻度负面 - 黄/橙色调
        "轻微疲惫": (255, 200, 50),     # 黄色 - 轻微疲劳
        "需要调节": (255, 180, 0),      # 橙黄 - 需要调整
        "轻微低落": (255, 160, 120),    # 浅橙红 - 轻微低落
        
        # 中度负面 - 橙红色调
        "疲惫待恢复": (255, 100, 0),    # 橙色 - 疲劳
        "情绪低落": (255, 80, 80),      # 浅红色 - 低落
        "需要休息": (255, 120, 60),     # 橙红 - 需要休息
        
        # 强烈负面 - 红色调
        "需要关注": (255, 50, 50),      # 红色 - 需要关注
        "情绪激动": (220, 40, 40),      # 深红 - 愤怒
        "身体不适": (200, 30, 30),      # 暗红 - 痛苦
        "反感厌恶": (180, 20, 20),      # 褐红 - 厌恶
    }

        # 情绪基础颜色映射（用于emotion_category的直接颜色）
        self.emotion_colors = {
            "积极": (255, 200, 0),     # 金色
            "平静": (180, 180, 200),   # 淡蓝灰
            "专注": (100, 150, 255),   # 淡蓝
            "疲惫": (255, 140, 0),     # 橙色
            "低落": (255, 100, 100),   # 浅红
            "愤怒": (220, 60, 60),     # 红色
            "痛苦": (200, 50, 50),     # 深红
            "厌恶": (180, 40, 40),     # 暗红
        }
    
    def load_chinese_font(self):
        """加载中文字体"""
        try:
            # 获取当前文件所在目录（analyzer.py所在目录）
            current_dir = os.path.dirname(os.path.abspath(__file__))
            
            # 获取DACHUANG目录
            dachuang_dir = os.path.dirname(current_dir)
            
            # 构建font.TTF的完整路径
            font_ttf_path = os.path.join(dachuang_dir, "font.TTF")
            
            font_paths = [
                font_ttf_path,
                
                # 系统字体（备用）
                "C:/Windows/Fonts/simhei.ttf",
                "C:/Windows/Fonts/simsun.ttc",
                "C:/Windows/Fonts/msyh.ttc",
            ]
            
            for font_path in font_paths:
                if os.path.exists(font_path):
                    try:
                        # 设置字体大小
                        font_size = 36
                        # 加载字体 - 调整字体大小以获得更好的显示效果
                        if font_path.endswith('.ttc'):
                            # .ttc字体集合
                            font = ImageFont.truetype(font_path, size=font_size, index=0)
                        else:
                            # .ttf单个字体
                            font = ImageFont.truetype(font_path, size=font_size)
                        
                        # 测试字体是否能显示中文
                        test_img = Image.new('RGB', (100, 50), color='white')
                        draw = ImageDraw.Draw(test_img)
                        test_text = "测试"
                        draw.text((10, 10), test_text, font=font, fill='black')
                        
                        print(f"成功加载字体: {os.path.basename(font_path)}")
                        
                        return font
                        
                    except Exception as load_error:
                        print(f"加载失败 {os.path.basename(font_path)}: {load_error}")
                        continue
            
            print("未找到任何可用的字体文件")
            
            # 如果都没有，尝试默认字体
            try:
                default_font = ImageFont.load_default()
                print("使用PIL默认字体（可能不支持中文）")
                return default_font
            except:
                print("无法加载任何字体")
                return None
                
        except Exception as e:
            print(f"字体加载过程出错: {e}")
            return None
    
    def detect_faces(self, frame):
        """检测人脸并返回第一个人脸的位置"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            # 只返回第一个人脸
            x, y, w, h = faces[0]
            self.current_face_rect = (x, y, w, h)
            
            # 如果还没有锁定的人脸，或者当前人脸位置变化较大，则更新锁定的人脸
            if (self.locked_face_rect is None or 
                self._face_distance(self.locked_face_rect, self.current_face_rect) > 50):
                self.locked_face_rect = self.current_face_rect
            
            return self.locked_face_rect
        else:
            self.current_face_rect = None
            return None
    
    def _face_distance(self, rect1, rect2):
        """计算两个人脸矩形之间的距离"""
        x1, y1, w1, h1 = rect1
        x2, y2, w2, h2 = rect2
        
        # 计算两个矩形中心的距离
        center1 = (x1 + w1/2, y1 + h1/2)
        center2 = (x2 + w2/2, y2 + h2/2)
        
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    def draw_face_lock_effect(self, frame, face_rect):
        """在人脸上绘制锁定特效"""
        if face_rect is None:
            return frame
        
        x, y, w, h = face_rect
        
        # 绘制人脸矩形框
        cv2.rectangle(frame, (x, y), (x+w, y+h), config.COLORS["face_frame"], 2)
        
        # 绘制锁定特效 - 四个角的L形标记
        corner_length = min(w, h) // 4
        
        # 左上角
        cv2.line(frame, (x, y), (x+corner_length, y), config.COLORS["lock_effect"], 3)
        cv2.line(frame, (x, y), (x, y+corner_length), config.COLORS["lock_effect"], 3)
        
        # 右上角
        cv2.line(frame, (x+w, y), (x+w-corner_length, y), config.COLORS["lock_effect"], 3)
        cv2.line(frame, (x+w, y), (x+w, y+corner_length), config.COLORS["lock_effect"], 3)
        
        # 左下角
        cv2.line(frame, (x, y+h), (x+corner_length, y+h), config.COLORS["lock_effect"], 3)
        cv2.line(frame, (x, y+h), (x, y+h-corner_length), config.COLORS["lock_effect"], 3)
        
        # 右下角
        cv2.line(frame, (x+w, y+h), (x+w-corner_length, y+h), config.COLORS["lock_effect"], 3)
        cv2.line(frame, (x+w, y+h), (x+w, y+h-corner_length), config.COLORS["lock_effect"], 3)
        
        # 在框上方显示"已锁定"文字
        cv2.putText(frame, "LOCKED", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLORS["lock_effect"], 1)
        
        return frame
    
    def put_chinese_text(self, img, text, position, color):
        """在图像上绘制中文文本"""
        if self.font:
            try:
                # 将OpenCV图像转换为PIL图像
                img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(img_pil)
                
                # 绘制文本
                draw.text(position, text, font=self.font, fill=color)
                
                # 转换回OpenCV格式
                return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"绘制中文文本错误: {e}")
                # 如果绘制失败，回退到OpenCV
                cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                return img
        else:
            # 如果没有中文字体，使用OpenCV的putText
            cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            return img
    
    def image_to_base64(self, image_data):
        """将图片数据转换为base64格式"""
        success, buffer = cv2.imencode('.png', image_data, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if success:
            base64_image = base64.b64encode(buffer).decode('utf-8')
            return base64_image
        return None
    
    def analyze_frame(self, frame):
        """分析帧 - 获取情绪描述和疲劳等级"""
        self.analysis_count += 1
        
        try:
            base64_image = self.image_to_base64(frame)
            if not base64_image:
                print("无法编码图像")
                return None
            
            # 优化的提示词，要求更具体的分类
            prompt = """
请仔细观察这张图片中的人物面部表情，准确识别所有情绪特征：

**需要关注的表情特征：**

【正面情绪特征】
- 快乐：嘴角上扬、眼周皱纹、脸颊鼓起、眼睛微眯
- 微笑：嘴角轻微上扬、面部放松、眼神温和
- 大笑：嘴巴张开、牙齿露出、眼睛眯成缝、脸颊明显鼓起

【负面情绪特征】
- 悲伤：眼角下垂、嘴角下垂、眉头紧锁、眼泪
- 愤怒：眉头紧锁、瞪眼、咬紧牙关、脸色发红
- 痛苦：面部扭曲、眉头紧锁、眼睛紧闭
- 厌恶：鼻子皱起、上唇上提、撇嘴

【中性特征】
- 平静：面部放松、表情自然、无明显情绪特征
- 专注：凝视、眉头微皱、嘴唇微抿

**判断要求：**
1. 优先识别明显表情：如果有明显笑容（嘴角明显上扬），优先识别为快乐/微笑/大笑
2. 对于轻微表情：如果看到嘴角轻微上扬但不确定，可识别为"微笑"而非"平静"
3. 负面情绪：只有看到明显负面特征时才识别
4. 中性表情：只有当面部完全放松无表情时才识别为"平静"

请严格按此格式输出：
情绪：[一个准确的情绪词]
疲劳：[精神饱满/精力尚可/建议休息]
"""
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text", 
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ]
            
            # 使用流式调用
            completion = self.client.chat.completions.create(
                model=config.MULTIMODAL_MODEL,
                messages=messages,
                modalities=["text"],
                stream=True,
                stream_options={"include_usage": True},
            )
            
            # 收集流式响应
            full_response = ""
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
            
            print(f"模型响应: {full_response}")
            
            # 解析响应
            result = self.parse_analysis_response_enhanced(full_response, frame)
            if result:
                self.success_count += 1
            return result
            
        except Exception as e:
            print(f"API调用错误: {e}")
            return None
    
    def categorize_emotion(self, emotion_word):
        """简化的情绪分类，不依赖历史"""
        emotion_word = emotion_word.strip().lower()
        
        # 积极情绪
        if any(word in emotion_word for word in ["快乐", "开心", "喜悦", "愉快", "微笑", "高兴", "欢乐", "兴奋", 
                                            "满意", "幸福", "大笑", "笑嘻嘻", "笑眯眯", "笑容", "欢笑", "哈哈"]):
            return "积极"
        
        # 负面情绪
        elif any(word in emotion_word for word in ["悲伤", "难过", "忧郁", "沮丧", "失落", "痛哭", "泪"]):
            return "低落"
        elif any(word in emotion_word for word in ["愤怒", "生气", "恼怒", "烦躁", "不满", "怒"]):
            return "愤怒"
        elif any(word in emotion_word for word in ["痛苦", "疼痛", "难受", "痛"]):
            return "痛苦"
        elif any(word in emotion_word for word in ["厌恶", "反感", "讨厌", "恶心"]):
            return "厌恶"
        
        # 其他状态
        elif any(word in emotion_word for word in ["疲惫", "疲倦", "困", "劳累", "倦怠"]):
            return "疲惫"
        elif any(word in emotion_word for word in ["专注", "认真", "思考", "投入", "沉思"]):
            return "专注"
        else:
            return "平静"  # 默认
    
    def combine_state(self, emotion, fatigue):
        """简化的状态融合，不依赖历史"""
        # 基础组合逻辑
        if fatigue == "精神饱满" and emotion == "积极":
            if "大笑" in self.latest_result.get("emotion_raw", ""):
                return "活力充沛 😄"
            elif "微笑" in self.latest_result.get("emotion_raw", ""):
                return "心情愉悦 "
            else:
                return "精神饱满"
        elif fatigue == "精神饱满" and emotion == "平静":
            return "状态良好"
        elif fatigue == "建议休息" and emotion in ["疲惫", "低落"]:
            return "疲惫待恢复"
        elif fatigue == "建议休息" and emotion == "积极":
            return "愉悦但疲惫"
        elif fatigue == "建议休息" and emotion in ["愤怒", "痛苦", "厌恶"]:
            return "需要关注 "
        elif fatigue == "精力尚可" and emotion == "平静":
            return "状态平稳"
        elif fatigue == "精力尚可" and emotion == "积极":
            return "心情不错"
        elif fatigue == "精力尚可" and emotion == "专注":
            return "专注中"
        elif fatigue == "精力尚可" and emotion in ["低落", "愤怒", "痛苦", "厌恶"]:
            return "需要调节"
        else:
            # 简单组合
            return f"{emotion}·{fatigue}"
        
    def combine_state_enhanced(self, emotion, fatigue, negative_intensity):
        """增强的状态融合逻辑 - 考虑负面强度"""
        # 如果是高强度负面
        if negative_intensity >= 3:
            if emotion == "低落":
                return "情绪低落"
            elif emotion == "愤怒":
                return "情绪激动"
            elif emotion == "痛苦":
                return "身体不适"
            elif emotion == "厌恶":
                return "反感厌恶"
            else:
                return "需要关注"
        
        # 如果是中低强度负面
        elif negative_intensity >= 1:
            return f"轻微{emotion}"
        
        # 正常状态融合
        return self.combine_state(emotion, fatigue)
    
    def parse_analysis_response_enhanced(self, response, frame=None):
        """简化的解析逻辑 - 每次分析独立，不考虑历史"""
        try:
            emotion_raw = "平静"  # 默认
            fatigue_level = "精力尚可"  # 默认
            
            # 1. 解析原始情绪词（与之前相同）
            emotion_patterns = ["情绪：", "情绪:", "表情：", "表情:"]
            for pattern in emotion_patterns:
                if pattern in response:
                    start = response.find(pattern) + len(pattern)
                    end_line = response.find("\n", start)
                    if end_line == -1:
                        end_line = len(response)
                    emotion_raw = response[start:end_line].strip()
                    emotion_raw = emotion_raw.replace("。", "").replace("，", "").replace(",", "").replace(".", "")
                    break
            
            # 2. 检查负面关键词（仅本次分析）
            is_strong_negative = False
            negative_detected = None
            
            for keyword in self.negative_keywords_strong:
                if keyword in response or keyword in emotion_raw:
                    is_strong_negative = True
                    negative_detected = keyword
                    print(f"检测到强烈负面关键词: {keyword}")
                    break
            
            # 3. 检查笑容关键词
            smile_keywords = ["微笑", "笑容", "笑", "大笑", "笑嘻嘻", "笑眯眯", "欢笑", "哈哈", "开心"]
            laugh_keywords = ["大笑", "哈哈", "哈哈大笑", "开怀大笑", "笑出声", "捧腹大笑"]
            
            is_smiling = False
            is_laughing = False
            smile_detected = None
            
            for keyword in smile_keywords:
                if keyword in response or keyword in emotion_raw:
                    is_smiling = True
                    smile_detected = keyword
                    break
            
            for keyword in laugh_keywords:
                if keyword in response or keyword in emotion_raw:
                    is_laughing = True
                    smile_detected = keyword
                    break
            
            # 4. 提取疲劳等级
            fatigue_patterns = ["疲劳：", "疲劳:", "精力：", "精力:"]
            for pattern in fatigue_patterns:
                if pattern in response:
                    start = response.find(pattern) + len(pattern)
                    end = len(response)
                    fatigue_text = response[start:end].strip()
                    
                    for level in ["精神饱满", "精力尚可", "建议休息"]:
                        if level in fatigue_text:
                            fatigue_level = level
                            break
                    
                    if fatigue_level == "精力尚可":
                        if any(word in fatigue_text for word in ["精神", "充沛", "饱满", "旺盛"]):
                            fatigue_level = "精神饱满"
                        elif any(word in fatigue_text for word in ["疲劳", "疲倦", "休息", "累", "困", "劳累"]):
                            fatigue_level = "建议休息"
                    break
            
            # 5. 情绪分类（不使用历史，仅本次分析）
            emotion_category = "平静"
            
            # 强烈负面处理
            if is_strong_negative and negative_detected:
                if negative_detected in ["悲伤", "难过", "忧郁", "痛哭", "泪流满面", "大哭", "抽泣"]:
                    emotion_category = "低落"
                    self.last_negative_intensity = 3
                elif negative_detected in ["愤怒", "生气", "恼怒", "发怒", "怒视", "怒目"]:
                    emotion_category = "愤怒"
                    self.last_negative_intensity = 3
                elif negative_detected in ["痛苦", "疼痛", "难受", "煎熬", "折磨", "剧痛"]:
                    emotion_category = "痛苦"
                    self.last_negative_intensity = 3
                elif negative_detected in ["厌恶", "反感", "讨厌", "恶心", "呕吐", "鄙夷"]:
                    emotion_category = "厌恶"
                    self.last_negative_intensity = 3
                else:
                    emotion_category = "负面"
                    self.last_negative_intensity = 2
            # 笑容处理
            elif is_smiling or is_laughing:
                emotion_category = "积极"
                if is_laughing:
                    emotion_raw = "大笑"
                    self.last_negative_intensity = 0
                else:
                    if emotion_raw == "平静":
                        emotion_raw = "微笑"
                    self.last_negative_intensity = 0
            else:
                # 直接分类，不使用平滑
                emotion_category = self.categorize_emotion(emotion_raw)
                self.last_negative_intensity = 0
            
            # 6. 状态融合（仅基于当前状态）
            combined_state = self.combine_state_enhanced(emotion_category, fatigue_level, 
                                                    self.last_negative_intensity)
            
            # 7. 颜色分配（仅基于当前状态）
            if emotion_category in ["低落", "愤怒", "痛苦", "厌恶", "负面"]:
                intensity = self.last_negative_intensity
                if intensity >= 3:
                    display_color = (220, 40, 40)
                elif intensity >= 2:
                    display_color = (255, 80, 80)
                else:
                    display_color = (255, 140, 140)
            elif emotion_category == "积极":
                if is_laughing or "大笑" in emotion_raw:
                    display_color = (255, 140, 0)
                elif is_smiling or "微笑" in emotion_raw or "笑容" in emotion_raw:
                    display_color = (255, 200, 100)
                else:
                    display_color = (255, 200, 0)
            elif emotion_category == "疲惫":
                if fatigue_level == "建议休息":
                    display_color = (255, 100, 0)
                else:
                    display_color = (255, 160, 80)
            elif emotion_category == "专注":
                display_color = (100, 150, 255)
            else:
                display_color = self.get_state_color(combined_state)
            
            # 8. 如果是负面情绪，调整疲劳等级
            if emotion_category in ["低落", "愤怒", "痛苦", "厌恶", "负面"] and fatigue_level == "精力尚可":
                fatigue_level = "建议休息"
            
            return {
                "emotion_raw": emotion_raw,
                "emotion_category": emotion_category,  # 直接使用，不平滑
                "fatigue_level": fatigue_level,        # 直接使用，不平滑
                "combined_state": combined_state,
                "display_color": display_color,
                "negative_intensity": self.last_negative_intensity,
                "negative_keyword_detected": negative_detected,
                "smile_detected": smile_detected,
                "timestamp": time.time(),
                "emotion_description": emotion_raw
            }
                
        except Exception as e:
            print(f"分析响应解析错误: {e}")
            return {
                "emotion_raw": "平静",
                "emotion_category": "平静", 
                "fatigue_level": "精力尚可",
                "combined_state": "状态平稳",
                "display_color": self.get_state_color("状态平稳"),
                "negative_intensity": 0,
                "negative_keyword_detected": None,
                "smile_detected": None,
                "timestamp": time.time(),
                "emotion_description": "平静"
            }
        
    def has_slight_negative(self, emotion_text):
        """检测轻微负面词汇"""
        slight_negatives = [
            "忧郁", "郁闷", "消沉", "不开心", "不高兴",
            "不满", "不耐烦", "烦躁", "不安", "紧张",
            "担心", "忧虑", "焦虑", "害怕", "恐惧"
        ]
        
        emotion_text_lower = emotion_text.lower()
        for word in slight_negatives:
            if word in emotion_text_lower:
                return True
        return False
    
    def get_state_color(self, state_name):
        """获取状态对应的颜色，有完整的回退机制"""
        # 1. 首先在state_colors中查找
        if state_name in self.state_colors:
            return self.state_colors[state_name]
        
        # 2. 如果状态名包含情绪关键词，使用对应情绪颜色
        for emotion, color in self.emotion_colors.items():
            if emotion in state_name:
                return color
        
        # 3. 根据状态含义推断颜色
        state_lower = state_name.lower()
        
        if any(word in state_lower for word in ["开心", "快乐", "愉悦", "笑", "积极"]):
            return (255, 200, 0)  # 金色
        elif any(word in state_lower for word in ["疲惫", "疲劳", "累", "倦"]):
            return (255, 140, 0)  # 橙色
        elif any(word in state_lower for word in ["悲伤", "低落", "忧郁", "难过"]):
            return (255, 100, 100)  # 浅红
        elif any(word in state_lower for word in ["愤怒", "生气", "恼怒"]):
            return (220, 60, 60)  # 红色
        elif any(word in state_lower for word in ["专注", "认真", "思考"]):
            return (100, 150, 255)  # 淡蓝
        elif any(word in state_lower for word in ["平静", "平稳", "正常"]):
            return (180, 180, 200)  # 淡蓝灰
        
        # 4. 默认使用有辨识度的淡紫色，而不是白色
        return (200, 180, 255)  # 淡紫色
    
    def extract_info_from_text(self, text):
        """从文本中提取信息（回退方法）"""
        print(f"使用回退方法提取信息: {text}")
        text_lower = text.lower()
        
        # 提取疲劳等级关键词
        fatigue_level = "精力尚可"  # 默认
        fatigue_keywords = {
            "精神饱满": ["精神好", "精力充沛", "神采奕奕", "精神抖擞", "容光焕发", "充满活力"],
            "建议休息": ["疲惫", "疲倦", "劳累", "困倦", "疲劳", "累", "需要休息"]
        }
        
        for level, keywords in fatigue_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    fatigue_level = level
                    break
            if fatigue_level != "精力尚可":
                break
        
        # 提取情绪描述并分类
        emotion_desc = text[:100] if len(text) > 100 else text
        emotion_category = self.categorize_emotion(emotion_desc)
        
        # 平滑处理
        smoothed_emotion, smoothed_fatigue = self.smooth_result(emotion_category, fatigue_level)
        
        # 融合状态
        combined_state = self.combine_state(smoothed_emotion, smoothed_fatigue)
        
        return {
            "emotion_raw": emotion_desc[:20] if len(emotion_desc) > 20 else emotion_desc,
            "emotion_category": smoothed_emotion,
            "fatigue_level": smoothed_fatigue,
            "combined_state": combined_state,
            "display_color": self.get_state_color(combined_state),
            "timestamp": time.time()
        }
    
    def analyze_frame_async(self, frame):
        """异步分析帧"""
        if not self.is_analyzing and not self.tts_service.is_busy():
            self.is_analyzing = True
            thread = threading.Thread(target=self._analyze_frame_thread, args=(frame,))
            thread.daemon = True
            thread.start()
    
    def _analyze_frame_thread(self, frame):
        """分析帧的线程函数"""
        try:
            print("开始分析表情...")
            result = self.analyze_frame(frame)
            if result:
                self.latest_result = result
                print(f"分析完成: 原始={result['emotion_raw']}, 分类={result['emotion_category']}")
                print(f"    精力={result['fatigue_level']}, 融合={result['combined_state']}")
                
                # 分析完成，结果会通过main.py统一处理问候生成
            else:
                print("分析失败")
                
        except Exception as e:
            print(f"分析过程中出现错误: {e}")
        finally:
            self.is_analyzing = False
            print("分析完成，等待问候生成")
    
    def get_latest_result(self):
        """获取最新结果"""
        return self.latest_result
    
    def get_analysis_stats(self):
        """获取分析统计"""
        success_rate = self.success_count / self.analysis_count if self.analysis_count > 0 else 0
        return {
            "total_analysis": self.analysis_count,
            "successful_analysis": self.success_count,
            "success_rate": f"{success_rate:.1%}"
        }
    

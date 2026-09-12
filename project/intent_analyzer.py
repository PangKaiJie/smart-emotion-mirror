import json
import os
import re
from openai import OpenAI
import config

class IntentAnalyzer:
    """意图分析器 - 使用千问大模型分析用户指令意图"""
    
    # 支持的意图类型
    INTENT_MUSIC = "music"          # 音乐相关
    INTENT_SCHEDULE = "schedule"    # 日程相关
    INTENT_WEATHER = "weather"      # 天气查询
    INTENT_OUTDOOR = "outdoor"      # 外出提醒
    INTENT_HELP = "help"            # 帮助
    INTENT_GOODBYE = "goodbye"      # 结束对话
    INTENT_UNKNOWN = "unknown"      # 未知意图
    
    # 意图到功能的映射
    INTENT_DESCRIPTIONS = {
        INTENT_MUSIC: "播放音乐、想听歌、点歌等音乐相关",
        INTENT_SCHEDULE: "添加日程、创建提醒、记一下事情等日程相关",
        INTENT_WEATHER: "查询天气、今天天气怎么样等天气相关",
        INTENT_OUTDOOR: "要出门、外出提醒、出门提醒等外出相关",
        INTENT_HELP: "你能做什么、帮助、功能等询问帮助",
        INTENT_GOODBYE: "再见、拜拜、结束对话等结束相关",
    }
    
    def __init__(self, api_key):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        
        # 简单的关键词映射作为备用
        self.keyword_map = {
            self.INTENT_MUSIC: ["音乐", "歌", "播放", "听", "放点", "来点"],
            self.INTENT_SCHEDULE: ["日程", "提醒", "记一下", "安排", "待办", "事项"],
            self.INTENT_WEATHER: ["天气", "气温", "温度", "下雨", "晴天", "多云", "预报"],
            self.INTENT_OUTDOOR: ["出门", "外出", "出去", "走了", "离开", "要出门", "要出去"],
            self.INTENT_HELP: ["帮助", "功能", "做什么", "能干什么", "你会什么"],
            self.INTENT_GOODBYE: ["再见", "拜拜", "结束", "退出", "不说了", "下次聊"],
        }
    
    def analyze_intent(self, user_text, context=None):
        """
        使用大模型分析用户意图
        
        Args:
            user_text: 用户语音识别后的文本
            context: 对话上下文（可选）
            
        Returns:
            dict: {
                "intent": 意图类型,
                "confidence": 置信度(0-1),
                "params": 提取的参数,
                "reasoning": 分析理由
            }
        """
        try:
            # 构建提示词
            prompt = self._build_prompt(user_text, context)
            
            # 调用千问API
            response = self.client.chat.completions.create(
                model=config.MULTIMODAL_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"}  # 确保返回JSON
            )
            
            result_text = response.choices[0].message.content
            
            # 解析JSON
            try:
                # 清理响应，提取JSON部分
                if "```json" in result_text:
                    json_start = result_text.find("```json") + 7
                    json_end = result_text.find("```", json_start)
                    result_text = result_text[json_start:json_end].strip()
                elif "```" in result_text:
                    json_start = result_text.find("```") + 3
                    json_end = result_text.find("```", json_start)
                    result_text = result_text[json_start:json_end].strip()
                
                result = json.loads(result_text)
                
                # 验证必要字段
                if "intent" not in result:
                    result["intent"] = self.INTENT_UNKNOWN
                
                # 确保params字段存在
                if "params" not in result:
                    result["params"] = {}
                
                # 确保reasoning字段存在
                if "reasoning" not in result:
                    result["reasoning"] = "无分析理由"
                
                # 添加置信度（如果没有）
                if "confidence" not in result:
                    result["confidence"] = 0.8 if result["intent"] != self.INTENT_UNKNOWN else 0.3
                
                return result
                
            except json.JSONDecodeError as e:
                print(f"JSON解析失败: {e}")
                print(f"模型响应: {result_text}")
                return self._keyword_fallback(user_text)
                
        except Exception as e:
            print(f"意图分析API调用失败: {e}")
            return self._keyword_fallback(user_text)
    
    def _build_prompt(self, user_text, context):
        """构建意图分析提示词"""
        
        # 意图描述
        intent_desc = "\n".join([f"- {k}: {v}" for k, v in self.INTENT_DESCRIPTIONS.items()])
        
        # 上下文信息
        context_str = f"\n对话上下文: {context}" if context else ""
        
        prompt = f"""请分析用户的语音指令，判断其意图并提取关键参数。

用户说的话："{user_text}"{context_str}

支持的意图类型：
{intent_desc}

**分析规则：**
1. 优先匹配最具体的意图，例如"播放音乐"明确属于music
2. 对于音乐意图，提取音乐类型参数（如"伤感"、"动感"、"舒缓"）
3. 对于日程意图，提取时间、内容参数
4. 对于天气意图，提取城市参数（默认使用上海）
5. 如果用户询问天气状况（如“今天天气怎么样”、“外面下雨吗”），意图为 weather
6. 如果用户表示要离开（如“我要出门了”、“准备出去”），意图为 outdoor
7. 即使同时提到天气和出门，只要明确是询问天气，就归类为 weather
8. 如果无法匹配任何已知意图，返回unknown

请以JSON格式输出：
{{
    "intent": "意图类型",
    "confidence": 置信度(0-1之间的小数),
    "params": {{
        "music_type": "音乐类型（如果是音乐意图）",
        "schedule_time": "日程时间（如果是日程意图）",
        "schedule_content": "日程内容（如果是日程意图）",
        "city": "城市名称（如果是天气意图）"
    }},
    "reasoning": "简要分析理由"
}}

示例1：
输入："我想听点舒缓的音乐"
输出：{{
    "intent": "music",
    "confidence": 0.95,
    "params": {{"music_type": "舒缓"}},
    "reasoning": "用户明确指定要听舒缓的音乐"
}}

示例2：
输入："明天下午三点开会"
输出：{{
    "intent": "schedule",
    "confidence": 0.98,
    "params": {{"schedule_time": "15:00", "schedule_content": "开会"}},
    "reasoning": "用户提到具体时间和事项，是典型的日程添加"
}}

示例3：
输入："今天天气怎么样"
输出：{{
    "intent": "weather",
    "confidence": 0.99,
    "params": {{"city": "上海"}},
    "reasoning": "用户查询天气，未指定城市默认上海"
}}

请分析：
"""
        return prompt
    
    def _keyword_fallback(self, user_text):
        """关键词回退分析"""
        user_text_lower = user_text.lower()
        
        # 检查每个意图的关键词
        max_score = 0
        best_intent = self.INTENT_UNKNOWN
        best_params = {}
        
        for intent, keywords in self.keyword_map.items():
            score = 0
            for keyword in keywords:
                if keyword in user_text_lower:
                    score += 1
            
            if score > max_score:
                max_score = score
                best_intent = intent
        
        # 提取参数（简单版）
        params = {}
        if best_intent == self.INTENT_MUSIC:
            # 尝试提取音乐类型
            music_types = ["伤感", "动感", "舒缓", "快乐", "安静"]
            for mtype in music_types:
                if mtype in user_text:
                    params["music_type"] = mtype
                    break
        
        elif best_intent == self.INTENT_WEATHER:
            params["city"] = "上海"  # 默认城市
        
        return {
            "intent": best_intent,
            "confidence": max_score / 5 if max_score > 0 else 0.3,
            "params": params,
            "reasoning": "关键词匹配回退分析"
        }
    
    def is_music_intent(self, intent_result):
        """判断是否为音乐意图"""
        return intent_result.get("intent") == self.INTENT_MUSIC
    
    def is_schedule_intent(self, intent_result):
        """判断是否为日程意图"""
        return intent_result.get("intent") == self.INTENT_SCHEDULE
    
    def is_weather_intent(self, intent_result):
        """判断是否为天气意图"""
        return intent_result.get("intent") == self.INTENT_WEATHER
    
    def is_outdoor_intent(self, intent_result):
        """判断是否为外出意图"""
        return intent_result.get("intent") == self.INTENT_OUTDOOR
    
    def is_help_intent(self, intent_result):
        """判断是否为帮助意图"""
        return intent_result.get("intent") == self.INTENT_HELP
    
    def is_goodbye_intent(self, intent_result):
        """判断是否为结束意图"""
        return intent_result.get("intent") == self.INTENT_GOODBYE
    
    def is_unknown_intent(self, intent_result):
        """判断是否为未知意图"""
        return intent_result.get("intent") == self.INTENT_UNKNOWN or intent_result.get("confidence", 0) < 0.5


# 本地调试入口
if __name__ == "__main__":
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置环境变量 DASHSCOPE_API_KEY")

    analyzer = IntentAnalyzer(api_key)
    
    test_queries = [
        "我想听歌",
        "播放舒缓的音乐",
        "明天下午三点开会",
        "今天天气怎么样",
        "我要出门了",
        "你能做什么",
        "再见",
        "你好啊",
    ]
    
    for query in test_queries:
        print(f"\n测试: {query}")
        result = analyzer.analyze_intent(query)
        print(f"结果: {json.dumps(result, ensure_ascii=False, indent=2)}")

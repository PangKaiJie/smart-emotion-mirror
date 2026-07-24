import re
import json
import time
from datetime import datetime

class ScheduleManager:
    """日程管理器"""
    
    def __init__(self):
        self.current_schedule = None
        
        # 中文数字到阿拉伯数字的映射
        self.chinese_numbers = {
            '零': 0, '〇': 0, '一': 1, '二': 2, '三': 3, '四': 4,
            '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
            '十一': 11, '十二': 12, '十三': 13, '十四': 14, '十五': 15,
            '十六': 16, '十七': 17, '十八': 18, '十九': 19, '二十': 20,
            '二十一': 21, '二十二': 22, '二十三': 23, '二十四': 24,
            '两': 2, '俩': 2
        }
    
    def _chinese_to_arabic(self, chinese_num):
        """将中文数字转换为阿拉伯数字"""
        if chinese_num.isdigit():
            return int(chinese_num)
        
        if chinese_num in self.chinese_numbers:
            return self.chinese_numbers[chinese_num]
        
        # 处理复杂中文数字
        try:
            # 处理 "十X" 格式（如十一、十二）
            if chinese_num.startswith('十') and len(chinese_num) > 1:
                suffix = chinese_num[1:]
                if suffix in self.chinese_numbers:
                    return 10 + self.chinese_numbers[suffix]
            
            # 处理 "X十" 格式（如二十、三十）
            if chinese_num.endswith('十') and len(chinese_num) > 1:
                prefix = chinese_num[:-1]
                if prefix in self.chinese_numbers:
                    return self.chinese_numbers[prefix] * 10
            
            # 处理 "X十Y" 格式（如二十）
            if '十' in chinese_num:
                parts = chinese_num.split('十')
                if len(parts) == 2:
                    left = self.chinese_numbers.get(parts[0], 0) if parts[0] else 1
                    right = self.chinese_numbers.get(parts[1], 0) if parts[1] else 0
                    return left * 10 + right
        except:
            pass
            
        return None
    
    def _parse_time_24h(self, text):
        """解析24小时制时间（支持上午/下午/晚上/中午修饰词）"""
        text = text.strip()
        
        # 1. 先尝试匹配带修饰词的时间
        period_patterns = [
            (r'(上午|早上|早晨)([一二三四五六七八九十两]+)点', 0),  # 上午保持原样
            (r'(下午|晚上)([一二三四五六七八九十两]+)点', 12),     # 下午+12
            (r'(中午)([一二三四五六七八九十两]+)点', 0),            # 中午保持原样
        ]
        
        for pattern, add_hours in period_patterns:
            match = re.search(pattern, text)
            if match:
                period = match.group(1)
                chinese_hour = match.group(2)
                hour = self._chinese_to_arabic(chinese_hour)
                
                if hour is not None:
                    # 处理下午/晚上时间
                    if add_hours > 0 and hour < 12:
                        hour += add_hours
                    return hour, 0, period
        
        # 2. 匹配无修饰词的中文时间（24小时制）
        chinese_time_patterns = [
            # 十一点二十三分
            r'([一二三四五六七八九十两]+)点([一二三四五六七八九十两]+)分',
            # 十一点半
            r'([一二三四五六七八九十两]+)点半',
            # 十一点
            r'([一二三四五六七八九十两]+)点(?!半|\d)',
        ]
        
        for pattern in chinese_time_patterns:
            match = re.search(pattern, text)
            if match:
                chinese_hour = match.group(1)
                hour = self._chinese_to_arabic(chinese_hour)
                
                if hour is None:
                    continue
                
                minute = 0
                if '分' in pattern and len(match.groups()) >= 2:
                    chinese_minute = match.group(2)
                    minute = self._chinese_to_arabic(chinese_minute) or 0
                elif '半' in pattern:
                    minute = 30
                
                # 24小时制，直接使用（假设是0-23点）
                return hour, minute, None
        
        # 3. 匹配数字时间
        digit_patterns = [
            r'(\d{1,2})点(\d{1,2})分',
            r'(\d{1,2})点半',
            r'(\d{1,2})点',
            r'(\d{1,2})[:：](\d{1,2})',
        ]
        
        for pattern in digit_patterns:
            match = re.search(pattern, text)
            if match:
                hour = int(match.group(1))
                minute = 0
                if '分' in pattern and len(match.groups()) >= 2:
                    minute = int(match.group(2))
                elif '半' in pattern:
                    minute = 30
                elif ':' in pattern or '：' in pattern:
                    minute = int(match.group(2))
                
                return hour, minute, None
        
        return None, None, None
    
    def _extract_content(self, text, hour, minute, period):
        """内容提取"""
        
        # 找到时间位置
        time_pos = -1
        time_word_pos = -1
        for time_word in ['点', '分', '半']:
            pos = text.find(time_word)
            if pos != -1 and pos > time_pos:
                time_pos = pos
                time_word_pos = pos
        
        if time_pos != -1:
            # 取时间之后的内容
            after_time = text[time_pos+1:].strip()
            if after_time:
                # 移除常见前缀词
                prefix_words = ['要', '需要', '去', '做', '有', '安排']
                for word in prefix_words:
                    if after_time.startswith(word):
                        after_time = after_time[len(word):].strip()
                        break
                
                # 如果内容不为空，返回
                if after_time and len(after_time) >= 2:
                    return after_time
        
        # 如果没有找到时间位置，使用原来的逻辑但只移除完整的时间表达式
        # 创建时间模式的多种表示
        time_patterns = []
        
        if hour is not None:
            hour_strs = [str(hour)]
            for chinese, num in self.chinese_numbers.items():
                if num == hour:
                    hour_strs.append(chinese)
                    break
            
            if period:
                for hour_str in hour_strs:
                    time_patterns.append(f'{period}{hour_str}点')
            
            for hour_str in hour_strs:
                time_patterns.append(f'{hour_str}点')
                
                if minute == 30:
                    time_patterns.append(f'{hour_str}点半')
                elif minute > 0:
                    minute_strs = [str(minute)]
                    for chinese, num in self.chinese_numbers.items():
                        if num == minute:
                            minute_strs.append(chinese)
                            break
                    
                    for minute_str in minute_strs:
                        time_patterns.append(f'{hour_str}点{minute_str}分')
        
        # 按长度排序，先移除长的
        time_patterns.sort(key=len, reverse=True)
        
        # 移除时间部分
        cleaned_text = text
        for pattern in time_patterns:
            cleaned_text = cleaned_text.replace(pattern, '')

        # 移除标点符号
        import string
        punctuation = '，。！？；："\'、,.;:!?\'"'
        for p in punctuation:
            cleaned_text = cleaned_text.replace(p, '')
        
        # 清理空白
        cleaned_text = cleaned_text.strip()
        
        # 如果清理后内容为空或太短，使用"日程"作为默认
        if not cleaned_text or len(cleaned_text) < 2:
            cleaned_text = "日程"
        
        return cleaned_text
    
    def parse_and_create_schedule(self, text):
        """解析语音文本创建日程 - 增强版"""
        try:
            print(f"解析日程文本: {text}")
            
            # 解析时间
            hour, minute, period = self._parse_time_24h(text)
            
            # 如果时间解析失败，直接返回None
            if hour is None:
                print(f"无法解析时间，输入文本: {text}")
                return None
            
            # 格式化时间字符串
            time_str = f"{hour:02d}:{minute:02d}"
            
            # 提取日程内容
            content = self._extract_content(text, hour, minute, period)
            
            # 如果内容为空或太短，使用智能默认值
            if not content or len(content) < 2:
                content = "日程"
            
            # 创建日程对象
            schedule = {
                'time': time_str,
                'content': content,
                'period': period,  # 保存时间段信息
                'created_at': time.time(),
                'reminded': False,
                'raw_text': text  # 保留原始输入文本
            }
            
            self.current_schedule = schedule
            
            print(f"创建日程成功: {time_str} - {content}")
            return schedule
            
        except Exception as e:
            print(f"解析日程失败: {e}")
            import traceback
            traceback.print_exc()
            return None
        

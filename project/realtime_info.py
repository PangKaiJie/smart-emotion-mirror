import time
import os
import requests
from datetime import datetime
import threading
import json

class RealtimeInfoManager:
    """管理常态信息：时间和天气"""
    
    def __init__(self):
        self.current_time = ""
        self.current_weather = "获取天气中..."
        self.weather_icon = ""
        
        # 存储详细的天气数据
        self.detailed_weather_data = None  # 存储完整的天气信息
        self.weather_now = None  # 存储now部分的原始数据

        # 和风天气 API 配置
        self.api_host = os.getenv("QWEATHER_API_HOST", "devapi.qweather.com")
        self.api_key = os.getenv("QWEATHER_API_KEY", "")
        
        # 城市信息
        self.city_name = "上海"  # 默认城市
        self.location_id = None  # 通过API获取的LocationID
        
        # 应用状态
        self.running = True
        
        # 天气代码映射（根据 API 的 icon 字段）
        self.weather_icon_mapping = {
            "100": {"icon": "", "desc": "晴"},
            "101": {"icon": "", "desc": "多云"},
            "102": {"icon": "", "desc": "少云"},
            "103": {"icon": "", "desc": "晴间多云"},
            "104": {"icon": "", "desc": "阴"},
            # 添加更多天气代码映射...
            "300": {"icon": "", "desc": "阵雨"},
            "301": {"icon": "", "desc": "强阵雨"},
            "302": {"icon": "", "desc": "雷阵雨"},
            "303": {"icon": "", "desc": "强雷阵雨"},
            "304": {"icon": "", "desc": "雷阵雨伴有冰雹"},
            "305": {"icon": "", "desc": "小雨"},
            "306": {"icon": "", "desc": "中雨"},
            "307": {"icon": "", "desc": "大雨"},
            "308": {"icon": "", "desc": "极端降雨"},
            "309": {"icon": "", "desc": "毛毛雨/细雨"},
            "310": {"icon": "", "desc": "暴雨"},
            "311": {"icon": "", "desc": "大暴雨"},
            "312": {"icon": "", "desc": "特大暴雨"},
            "313": {"icon": "", "desc": "冻雨"},
            "400": {"icon": "", "desc": "小雪"},
            "401": {"icon": "", "desc": "中雪"},
            "402": {"icon": "", "desc": "大雪"},
            "403": {"icon": "", "desc": "暴雪"},
            "404": {"icon": "", "desc": "雨夹雪"},
            "405": {"icon": "", "desc": "雨雪天气"},
            "406": {"icon": "", "desc": "阵雨夹雪"},
            "407": {"icon": "", "desc": "阵雪"},
            "500": {"icon": "", "desc": "薄雾"},
            "501": {"icon": "", "desc": "雾"},
            "502": {"icon": "", "desc": "霾"},
            "503": {"icon": "", "desc": "扬沙"},
            "504": {"icon": "", "desc": "浮尘"},
            "507": {"icon": "", "desc": "沙尘暴"},
            "508": {"icon": "", "desc": "强沙尘暴"},
        }
    
    def start(self):
        """启动信息更新线程"""
        self.running = True
        
        # 1. 启动时间更新线程
        time_thread = threading.Thread(target=self._update_time_loop, daemon=True)
        time_thread.start()
        
        # 2. 同步执行IP定位和城市搜索
        print("常态信息管理器启动中...")
        
        # 先获取IP定位
        if self._get_location_by_ip():
            # 然后进行城市搜索获取LocationID
            if self._search_city_location():
                pass
            else:
                print(f"城市搜索失败，使用默认城市")
        else:
            print("IP定位失败，使用默认城市")
        
        # 3. 启动天气更新线程
        weather_thread = threading.Thread(target=self._update_weather_loop, daemon=True)
        weather_thread.start()
        
        print("常态信息管理器已启动")
    
    def stop(self):
        """停止信息更新"""
        self.running = False
        print("常态信息管理器已停止")
    
    def _update_time_loop(self):
        """持续更新时间（每秒）"""
        while self.running:
            now = datetime.now()
            self.current_time = now.strftime("%H:%M")
            time.sleep(1)
    
    def _update_weather_loop(self):
        """定期更新天气"""
        # 首次：立即更新天气
        if self.location_id:
            self._fetch_weather()
        else:
            print("无LocationID，跳过天气获取")
    
    def _get_location_by_ip(self):
        """通过ip-api.com获取IP定位"""
        try:
            response = requests.get(
                "http://ip-api.com/json/?fields=status,message,country,regionName,city,district,query",
                timeout=5
            )
            
            if response.status_code == 200:
                data = response.json()
                
                if data.get("status") == "success":
                    # 获取定位信息
                    city = data.get("city", "")
                    region = data.get("regionName", "")
                    country = data.get("country", "")
                    
                    print(f"ip-api.com定位结果: 国家={country}, 地区={region}, 城市={city}")
                    
                    # 优先使用城市名，如果为空则使用地区名
                    if city:
                        self.city_name = city
                    elif region:
                        self.city_name = region
                    else:
                        self.city_name = "上海"  # 默认
                    
                    return True
                else:
                    error_msg = data.get("message", "未知错误")
                    print(f"ip-api.com定位失败: {error_msg}")
            else:
                print(f"ip-api.com请求失败: HTTP {response.status_code}")
        
        except requests.exceptions.Timeout:
            print("ip-api.com请求超时")
        except requests.exceptions.ConnectionError:
            print("ip-api.com网络连接错误")
        except Exception as e:
            print(f"ip-api.com定位异常: {e}")
        
        # 如果失败，使用默认城市
        self.city_name = "上海"
        return True  # 即使失败也返回True，使用默认城市继续
    
    def _search_city_location(self):
        """使用城市搜索API获取LocationID"""
        try:
            if not self.city_name:
                print("城市名称为空，使用默认")
                self.city_name = "上海"
            
            
            # 构建城市搜索API请求
            search_url = f"https://{self.api_host}/geo/v2/city/lookup"
            params = {
                "location": self.city_name,
                "key": self.api_key,
                "number": 5  # 返回前5个结果
            }
            
            response = requests.get(search_url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                
                if data.get("code") == "200" and "location" in data:
                    locations = data["location"]
                    
                    if locations:
                        # 选择第一个结果（通常是最相关的）
                        first_location = locations[0]
                        self.location_id = first_location.get("id")
                        self.city_name = first_location.get("name", self.city_name)
                        
                        return True
                    else:
                        print(f"未找到城市: {self.city_name}")
                else:
                    print(f"城市搜索API返回错误: {data.get('code')}")
            else:
                print(f"城市搜索请求失败: HTTP {response.status_code}")
                
        except requests.exceptions.Timeout:
            print("城市搜索请求超时")
        except requests.exceptions.ConnectionError:
            print("城市搜索网络连接错误")
        except Exception as e:
            print(f"城市搜索异常: {e}")
        
        # 搜索失败时，尝试使用上海作为默认
        if not self.location_id:
            print("尝试搜索默认城市: 上海")
            self.city_name = "上海"
            return self._search_city_location()  # 递归尝试
        
        return False
    
    def _fetch_weather(self):
        """使用LocationID获取实时天气"""
        try:
            if not self.location_id:
                print("无LocationID，无法获取天气")
                return False
            
            print(f"正在获取{self.city_name}的天气...")
            
            # 构建天气API请求
            weather_url = f"https://{self.api_host}/v7/weather/now"
            params = {
                "location": self.location_id,
                "key": self.api_key
            }
            
            response = requests.get(weather_url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                
                if data.get("code") == "200" and "now" in data:
                    weather_now = data["now"]

                    # 存储详细的原始数据
                    self.weather_now = weather_now  # 存储now数据
                    self.detailed_weather_data = data  # 存储完整数据

                    # 提取天气信息
                    temp = weather_now.get("temp", "0")
                    weather_text = weather_now.get("text", "未知")
                    icon_code = weather_now.get("icon", "100")
                    
                    # 获取图标和描述
                    icon_info = self.weather_icon_mapping.get(
                        icon_code, 
                        {"icon": "", "desc": "晴"}
                    )
                    
                    # 构建显示文本
                    weather_display = f"{weather_text} {temp}℃"
                    
                    self.current_weather = weather_display
                    self.weather_icon = icon_info["icon"]
                    self.last_weather_update = time.time()
                    
                    # 打印详细天气信息
                    feels_like = weather_now.get("feelsLike", temp)
                    humidity = weather_now.get("humidity", "0")
                    wind_dir = weather_now.get("windDir", "未知")
                    wind_scale = weather_now.get("windScale", "0")
                    
                    print(f"天气更新成功: {self.city_name} {weather_display}")
                    print(f"  体感温度: {feels_like}℃, 湿度: {humidity}%, 风向: {wind_dir} {wind_scale}级")
                    return True
                else:
                    code = data.get("code", "未知")
                    print(f"天气API返回错误代码: {code}")
            else:
                print(f"天气请求失败: HTTP {response.status_code}")
                
        except requests.exceptions.Timeout:
            print("天气请求超时")
        except requests.exceptions.ConnectionError:
            print("天气网络连接错误")
        except Exception as e:
            print(f"天气获取异常: {e}")
        
        # 获取失败时的显示
        self.current_weather = "天气获取中..."
        self.weather_icon = ""
        return False
    
    def get_display_info(self):
        """获取显示信息"""
        return {
            "time": self.current_time,
            "weather": self.current_weather,
            "weather_icon": self.weather_icon
        }

    def get_simplified_weather(self):
        """获取简化的天气显示文本"""
        return self.current_weather
    
    def get_detailed_weather(self):
        """获取详细天气信息 - 直接从存储的数据中提取"""
        try:
            # 如果有存储的详细数据，直接使用
            if self.weather_now:
                detailed_info = {
                    "city": self.city_name,
                    "weather": self.weather_now.get("text", "未知"),
                    "temp": self.weather_now.get("temp", "0"),
                    "feelsLike": self.weather_now.get("feelsLike", "0"),
                    "humidity": f"{self.weather_now.get('humidity', '0')}%",
                    "wind": f"{self.weather_now.get('windDir', '未知')} {self.weather_now.get('windScale', '0')}级",
                    "pressure": f"{self.weather_now.get('pressure', '0')} hPa",
                    "vis": f"{self.weather_now.get('vis', '0')} km",
                    "cloud": f"{self.weather_now.get('cloud', '')}",  # 云量
                    "dew": f"{self.weather_now.get('dew', '')}",  # 露点温度
                    "precip": f"{self.weather_now.get('precip', '0.0')} mm",  # 降水量
                    "updateTime": self.detailed_weather_data.get("updateTime", "") if self.detailed_weather_data else "",
                    "advice_time": time.strftime("%H:%M", time.localtime())
                }
                
                # 添加wind360风向角度（如果可用）
                if "wind360" in self.weather_now:
                    detailed_info["wind360"] = self.weather_now.get("wind360")
                
                return detailed_info
                
        except Exception as e:
            print(f"从存储数据获取详细天气失败: {e}")
        
        # 如果存储的数据不可用，使用备用方法
        return self._get_fallback_weather_info()
    
    def get_stored_weather_data(self):
        """直接获取存储的原始天气数据"""
        return {
            "raw_data": self.detailed_weather_data,
            "now_data": self.weather_now,
            "city": self.city_name,
            "display_text": self.current_weather,
            "last_update": self.last_weather_update,
            "is_fresh": time.time() - self.last_weather_update < 600  # 10分钟内为新鲜数据
        }
    
    def _get_fallback_weather_info(self):
        """获取备用天气信息"""
        return {
            "city": self.city_name,
            "weather": self.current_weather.split(" ")[0] if " " in self.current_weather else "晴",
            "temp": "20",
            "feelsLike": "22",
            "humidity": "60%",
            "wind": "微风 2-3级",
            "pressure": "1013 hPa",
            "vis": "10 km",
            "updateTime": "",
            "advice_time": time.strftime("%H:%M", time.localtime())
        }

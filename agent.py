# agent.py
import os, json, requests
from dotenv import load_dotenv
from openai import OpenAI

# ---------- 0. 加载密钥 ----------
load_dotenv()
GH_TOKEN = os.getenv("GITHUB_TOKEN")
QKEY     = os.getenv("QWEATHER_KEY")
if not (GH_TOKEN and QKEY):
    exit("请先设置 .env 中的 GITHUB_TOKEN 和 QWEATHER_KEY")

# ---------- 1. 初始化大模型客户端 ----------
client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=GH_TOKEN,
)

# ---------- 2. 工具函数：查天气 ----------
def get_weather(city: str) -> str:
    """返回城市当前天气文本，失败返回错误提示"""
    # 2.1 把城市名转经纬度（免费接口）
    geo_url = f"https://geoapi.qweather.com/v2/city/lookup?location={city}&key={QKEY}"
    try:
        geo = requests.get(geo_url, timeout=5).json()
        lon, lat = geo["location"][0]["lon"], geo["location"][0]["lat"]
    except Exception as e:
        return f"找不到城市“{city}”：{e}"

    # 2.2 用经纬度查实时天气
    weather_url = f"https://devapi.qweather.com/v7/weather/now?location={lon},{lat}&key={QKEY}"
    try:
        w = requests.get(weather_url, timeout=5).json()
        temp = w["now"]["temp"]
        text = w["now"]["text"]
        return f"{city}当前天气：{text}，气温{temp}℃"
    except Exception as e:
        return f"天气接口异常：{e}"

# ---------- 3. 定义大模型可调用的工具 ----------
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "获取中国任意城市当前天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市中文名，如北京"}
            },
            "required": ["city"]
        }
    }
}]

# ---------- 4. 主循环 ----------
def chat(user_input: str):
    messages = [{"role": "user", "content": user_input}]
    # 4.1 首次请求大模型
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools,
        temperature=0
    )
    choice = response.choices[0]
    # 4.2 如果模型想调用工具
    if choice.finish_reason == "tool_calls":
        tool_call = choice.message.tool_calls[0]
        arg = json.loads(tool_call.function.arguments)
        city = arg["city"]
        weather_info = get_weather(city)          # 我们自己调 API
        # 把工具返回结果拼回对话
        messages.append(choice.message)           # 助手请求工具
        messages.append({                         # 工具返回
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": weather_info
        })
        # 4.3 再次请求大模型，用工具结果生成自然语言回答
        second = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0
        )
        return second.choices[0].message.content
    # 4.4 模型没触发工具，直接返回答案
    return choice.message.content

# ---------- 5. 命令行交互 ----------
if __name__ == "__main__":
    while True:
        try:
            user = input("\n你：")
            if user in {"q", "quit", "退出"}:
                break
            answer = chat(user)
            print("Agent：", answer)
        except KeyboardInterrupt:
            break

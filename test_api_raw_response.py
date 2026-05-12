"""
测试API原始响应

这个脚本会显示AI API的原始响应内容，
帮助调试为什么没有提炼出数据。
"""

import requests
import json
import os
import pytest
from src.config_manager import ConfigManager
from datetime import datetime

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_REAL_API_TESTS") != "1",
    reason="真实API手动测试默认跳过；设置 RUN_REAL_API_TESTS=1 后手动运行",
)


def test_api_raw_response():
    """测试API原始响应"""
    print("=" * 60)
    print("API原始响应测试")
    print("=" * 60)
    
    # 加载配置
    print("\n📋 加载配置...")
    config = ConfigManager()
    config.load_from_env()
    
    if not config.validate():
        print("❌ 配置验证失败！")
        return
    
    print(f"✅ 配置加载成功")
    print(f"   - API端点: {config.ai_api_endpoint}")
    print(f"   - AI模型: {config.ai_model}")
    
    # 构建测试提示词
    prompt = """你是一个对话数据提炼专家。我会给你一段完整的聊天记录，请你从中提炼出多条适合用于AI模型微调的问答对。

聊天记录：
[2024-01-16 10:00:00] 我: 你是什么模型
[2024-01-16 10:00:01] 对方: 我是一个AI助手
[2024-01-16 10:00:02] 我: 你能做什么
[2024-01-16 10:00:03] 对方: 我可以回答问题、提供建议、帮助解决问题

提炼要求：
1. 识别这段对话的主题（如"讨论去图书馆"、"聊周末计划"等）
2. 从完整对话中提炼出多个有价值的问答对
3. 每个问答对应该：
   - 保持对话的自然风格和语气
   - 具有独立的训练价值
   - 上下文连贯、逻辑清晰
   - 问题（instruction）和回答（output）都不为空
4. 可以从不同角度提炼：
   - 直接的问答对
   - 隐含的知识点
   - 对话风格和习惯
   - 情感表达方式

请以JSON数组格式返回提炼结果：
[
  {
    "instruction": "问题或指令",
    "output": "回答或响应"
  },
  {
    "instruction": "另一个问题",
    "output": "另一个回答"
  }
]"""
    
    print("\n📝 测试提示词:")
    print("-" * 60)
    print(prompt[:200] + "...")
    print("-" * 60)
    
    # 构建请求
    print("\n🔄 发送API请求...")
    
    session = requests.Session()
    session.headers.update({
        'Authorization': f'Bearer {config.ai_api_key}',
        'Content-Type': 'application/json'
    })
    
    request_body = {
        "model": config.ai_model,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.7
    }
    
    try:
        response = session.post(
            config.ai_api_endpoint,
            json=request_body,
            timeout=60
        )
        
        print(f"\n✅ API响应状态码: {response.status_code}")
        
        if response.status_code == 200:
            response_data = response.json()
            
            print("\n📦 完整响应结构:")
            print(json.dumps(response_data, indent=2, ensure_ascii=False)[:500] + "...")
            
            if 'choices' in response_data and len(response_data['choices']) > 0:
                content = response_data['choices'][0].get('message', {}).get('content', '')
                
                print("\n💬 AI返回的内容:")
                print("=" * 60)
                print(content)
                print("=" * 60)
                
                # 尝试解析JSON
                print("\n🔍 尝试解析JSON...")
                try:
                    # 尝试直接解析
                    data = json.loads(content)
                    print(f"✅ JSON解析成功！")
                    print(f"   - 类型: {type(data).__name__}")
                    print(f"   - 长度: {len(data) if isinstance(data, list) else 'N/A'}")
                    
                    if isinstance(data, list):
                        print(f"\n📋 提炼出的数据:")
                        for i, item in enumerate(data, 1):
                            print(f"\n  {i}. Instruction: {item.get('instruction', 'N/A')}")
                            print(f"     Output: {item.get('output', 'N/A')}")
                    
                except json.JSONDecodeError as e:
                    print(f"❌ JSON解析失败: {e}")
                    
                    # 尝试提取JSON数组
                    print("\n🔍 尝试从文本中提取JSON数组...")
                    start_idx = content.find('[')
                    end_idx = content.rfind(']')
                    
                    if start_idx != -1 and end_idx != -1:
                        json_str = content[start_idx:end_idx + 1]
                        print(f"   找到JSON数组: {json_str[:100]}...")
                        
                        try:
                            data = json.loads(json_str)
                            print(f"✅ 提取的JSON解析成功！")
                            print(f"   - 类型: {type(data).__name__}")
                            print(f"   - 长度: {len(data) if isinstance(data, list) else 'N/A'}")
                        except json.JSONDecodeError as e2:
                            print(f"❌ 提取的JSON解析也失败: {e2}")
                    else:
                        print("   未找到JSON数组标记")
            else:
                print("❌ 响应中没有choices字段或为空")
        else:
            print(f"❌ API请求失败")
            print(f"   响应内容: {response.text}")
            
    except Exception as e:
        print(f"\n❌ 发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_api_raw_response()

"""
手动测试API连通性

这个脚本会使用真实的API配置测试连通性，
使用简单对话来验证API是否正常工作。
"""

from src.config_manager import ConfigManager
from src.ai_topic_analyzer import AITopicAnalyzer
from src.data_models import TopicGroup, Message
from datetime import datetime
import os
import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_REAL_API_TESTS") != "1",
    reason="真实API手动测试默认跳过；设置 RUN_REAL_API_TESTS=1 后手动运行",
)


def test_api_connectivity():
    """测试API连通性"""
    print("=" * 60)
    print("API连通性测试")
    print("=" * 60)
    
    # 加载配置
    print("\n📋 步骤 1: 加载配置...")
    config = ConfigManager()
    config.load_from_env()
    
    if not config.validate():
        print("❌ 配置验证失败！请检查.env文件")
        return False
    
    print(f"✅ 配置加载成功")
    print(f"   - API端点: {config.ai_api_endpoint}")
    print(f"   - AI模型: {config.ai_model}")
    print(f"   - API密钥: {'*' * 20}{config.ai_api_key[-4:] if len(config.ai_api_key) > 4 else '****'}")
    
    # 创建AI分析器
    print("\n🤖 步骤 2: 初始化AI分析器...")
    analyzer = AITopicAnalyzer(
        api_key=config.ai_api_key,
        endpoint=config.ai_api_endpoint,
        model=config.ai_model,
        max_retries=3
    )
    print("✅ AI分析器初始化成功")
    
    # 创建测试主题
    print("\n💬 步骤 3: 创建测试主题...")
    test_messages = [
        Message(
            local_id=1,
            create_time=int(datetime.now().timestamp()),
            formatted_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            type="text",
            local_type=1,
            content="你是什么模型",
            is_send=1,
            sender_display_name="我",
        ),
        Message(
            local_id=2,
            create_time=int(datetime.now().timestamp()) + 1,
            formatted_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            type="text",
            local_type=1,
            content="我是一个AI助手",
            is_send=0,
            sender_display_name="对方",
        ),
        Message(
            local_id=3,
            create_time=int(datetime.now().timestamp()) + 2,
            formatted_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            type="text",
            local_type=1,
            content="你能做什么",
            is_send=1,
            sender_display_name="我",
        ),
        Message(
            local_id=4,
            create_time=int(datetime.now().timestamp()) + 3,
            formatted_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            type="text",
            local_type=1,
            content="我可以回答问题、提供建议、帮助解决问题",
            is_send=0,
            sender_display_name="对方",
        )
    ]
    
    test_topic = TopicGroup(
        topic_id="test_connectivity",
        messages=test_messages,
        start_time=int(datetime.now().timestamp()),
        end_time=int(datetime.now().timestamp()) + 3,
        message_count=4,
        formatted_start_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        formatted_end_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    
    print("✅ 测试主题创建成功")
    print(f"   - 消息数量: {len(test_messages)}")
    print(f"   - 测试问题: {test_messages[0].content}")
    
    # 调用API测试
    print("\n🔄 步骤 4: 调用AI API...")
    print("   (这可能需要几秒钟...)")
    
    try:
        result = analyzer.analyze_topic(test_topic)
        
        if result is not None and isinstance(result, list):
            print("\n✅ API连通性测试通过！")
            print(f"   - 返回类型: {type(result).__name__}")
            print(f"   - 返回数据条数: {len(result)}")
            
            if len(result) > 0:
                print("\n📝 AI返回的数据:")
                print("-" * 60)
                for i, pair in enumerate(result, 1):
                    print(f"\n数据 {i}:")
                    print(f"  Instruction: {pair.instruction}")
                    print(f"  Output: {pair.output}")
                print("-" * 60)
            else:
                print("\n⚠️  API响应正常，但未提炼出数据（这是正常的，测试消息可能太简单）")
            
            return True
        else:
            print("\n❌ API连通性测试失败：返回格式不正确")
            return False
            
    except Exception as e:
        print(f"\n❌ API连通性测试失败：{str(e)}")
        print("\n💡 可能的原因：")
        print("   1. API密钥不正确")
        print("   2. API端点不正确")
        print("   3. 模型名称不正确")
        print("   4. 网络连接问题")
        return False


if __name__ == "__main__":
    success = test_api_connectivity()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 测试结果: 成功")
    else:
        print("❌ 测试结果: 失败")
    print("=" * 60)

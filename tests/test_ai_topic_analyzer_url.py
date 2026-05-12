"""
测试AITopicAnalyzer的URL处理

验证AITopicAnalyzer能够正确处理不同格式的API端点URL
"""

import pytest
from src.ai_topic_analyzer import AITopicAnalyzer


class TestAITopicAnalyzerURL:
    """测试AITopicAnalyzer的URL处理"""
    
    def test_base_url_without_path(self):
        """测试基础URL（不带路径）会自动添加/v1/chat/completions"""
        analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://api.deepseek.com",
            model="test-model"
        )
        
        assert analyzer.endpoint == "https://api.deepseek.com/v1/chat/completions"
    
    def test_base_url_with_trailing_slash(self):
        """测试带末尾斜杠的基础URL"""
        analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://api.deepseek.com/",
            model="test-model"
        )
        
        assert analyzer.endpoint == "https://api.deepseek.com/v1/chat/completions"
    
    def test_url_with_v1(self):
        """测试已包含/v1的URL"""
        analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://api.deepseek.com/v1",
            model="test-model"
        )
        
        assert analyzer.endpoint == "https://api.deepseek.com/v1/chat/completions"
    
    def test_url_with_v1_and_trailing_slash(self):
        """测试已包含/v1/的URL"""
        analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://api.deepseek.com/v1/",
            model="test-model"
        )
        
        assert analyzer.endpoint == "https://api.deepseek.com/v1/chat/completions"
    
    def test_complete_url(self):
        """测试完整URL（已包含/chat/completions）不会被修改"""
        analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://api.deepseek.com/v1/chat/completions",
            model="test-model"
        )
        
        assert analyzer.endpoint == "https://api.deepseek.com/v1/chat/completions"
    
    def test_dashscope_url(self):
        """测试阿里云通义千问的URL"""
        analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model="qwen-plus"
        )
        
        assert analyzer.endpoint == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    
    def test_custom_url_without_v1(self):
        """测试自定义URL（不包含v1）"""
        analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://custom.api.com",
            model="custom-model"
        )
        
        assert analyzer.endpoint == "https://custom.api.com/v1/chat/completions"

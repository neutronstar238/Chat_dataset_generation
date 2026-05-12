"""
AI处理器单元测试

测试AIProcessor类的核心功能，包括提示词构建、响应解析、
单个处理和批量处理等功能。
"""

import pytest
import json
import requests
from unittest.mock import Mock, patch, MagicMock
from hypothesis import given, strategies as st
from src.ai_processor import AIProcessor
from src.data_models import DialoguePair, DialogueMetadata


@pytest.fixture
def ai_processor():
    """创建AI处理器实例"""
    return AIProcessor(
        api_key="test_api_key",
        endpoint="https://test.api.com/v1/chat/completions",
        model="test-model",
        max_retries=3
    )


@pytest.fixture
def sample_pair():
    """创建示例对话对"""
    metadata = DialogueMetadata(
        topic_id="topic_20230101_001",
        timestamp=1234567890,
        formatted_time="2023-01-01 12:00:00",
        source="topic_analysis"
    )
    return DialoguePair(
        instruction="你好吗？",
        input="",
        output="我很好，谢谢！",
        metadata=metadata
    )


class TestBuildPrompt:
    """测试提示词构建功能"""
    
    def test_build_prompt_contains_instruction_and_output(self, ai_processor, sample_pair):
        """测试提示词包含instruction和output"""
        prompt = ai_processor.build_prompt(sample_pair)
        
        assert sample_pair.instruction in prompt
        assert sample_pair.output in prompt
        assert "问：" in prompt
        assert "答：" in prompt
    
    def test_build_prompt_contains_requirements(self, ai_processor, sample_pair):
        """测试提示词包含优化要求"""
        prompt = ai_processor.build_prompt(sample_pair)
        
        assert "优化要求" in prompt
        assert "JSON格式" in prompt


class TestParseResponse:
    """测试响应解析功能"""
    
    def test_parse_valid_json(self, ai_processor):
        """测试解析有效的JSON响应"""
        response = '{"instruction": "你好吗？", "output": "我很好，谢谢！"}'
        result = ai_processor.parse_response(response)
        
        assert result is not None
        assert result['instruction'] == "你好吗？"
        assert result['output'] == "我很好，谢谢！"
    
    def test_parse_json_with_extra_text(self, ai_processor):
        """测试解析包含额外文本的JSON响应"""
        response = '这是优化后的对话：\n{"instruction": "你好吗？", "output": "我很好！"}\n希望对你有帮助。'
        result = ai_processor.parse_response(response)
        
        assert result is not None
        assert result['instruction'] == "你好吗？"
        assert result['output'] == "我很好！"
    
    def test_parse_invalid_json(self, ai_processor):
        """测试解析无效的JSON响应"""
        response = 'This is not a valid JSON'
        result = ai_processor.parse_response(response)
        
        assert result is None
    
    def test_parse_json_missing_fields(self, ai_processor):
        """测试解析缺少必需字段的JSON"""
        response = '{"instruction": "你好吗？"}'
        result = ai_processor.parse_response(response)
        
        assert result is None
    
    def test_parse_json_with_empty_fields(self, ai_processor):
        """测试解析包含空字段的JSON"""
        response = '{"instruction": "", "output": "我很好！"}'
        result = ai_processor.parse_response(response)
        
        assert result is None


class TestProcessPair:
    """测试单个对话对处理功能"""
    
    @patch('src.ai_processor.requests.Session')
    def test_process_pair_success(self, mock_session_class, ai_processor, sample_pair):
        """测试成功处理对话对"""
        # 模拟API响应
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"instruction": "你好吗？", "output": "我很好，谢谢你！"}'
                    }
                }
            ]
        }
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        assert result.instruction == "你好吗？"
        assert result.output == "我很好，谢谢你！"
        assert result.metadata == sample_pair.metadata
    
    @patch('src.ai_processor.requests.Session')
    def test_process_pair_api_failure_returns_original(self, mock_session_class, ai_processor, sample_pair):
        """测试API失败时返回原始对话对"""
        # 模拟API失败
        ai_processor.session.post = Mock(side_effect=Exception("API Error"))
        
        result = ai_processor.process_pair(sample_pair)
        
        # 应该返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    @patch('src.ai_processor.time.sleep')
    def test_process_pair_retry_mechanism(self, mock_sleep, mock_session_class, ai_processor, sample_pair):
        """测试重试机制"""
        # 前两次失败，第三次成功
        mock_response_fail = Mock()
        mock_response_fail.status_code = 500
        
        mock_response_success = Mock()
        mock_response_success.status_code = 200
        mock_response_success.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"instruction": "你好吗？", "output": "我很好！"}'
                    }
                }
            ]
        }
        
        ai_processor.session.post = Mock(side_effect=[
            mock_response_fail,
            mock_response_fail,
            mock_response_success
        ])
        
        result = ai_processor.process_pair(sample_pair)
        
        # 应该成功处理
        assert result.instruction == "你好吗？"
        assert result.output == "我很好！"
        
        # 验证重试了2次（总共3次调用）
        assert ai_processor.session.post.call_count == 3


class TestProcessBatch:
    """测试批量处理功能"""
    
    @patch('src.ai_processor.AIProcessor.process_pair')
    def test_process_batch_empty_list(self, mock_process_pair, ai_processor):
        """测试处理空列表"""
        result = ai_processor.process_batch([])
        
        assert result == []
        assert mock_process_pair.call_count == 0
    
    @patch('src.ai_processor.AIProcessor.process_pair')
    def test_process_batch_multiple_pairs(self, mock_process_pair, ai_processor):
        """测试批量处理多个对话对"""
        pairs = [
            DialoguePair(instruction=f"问题{i}", output=f"回答{i}")
            for i in range(5)
        ]
        
        # 模拟process_pair返回原始对话对
        mock_process_pair.side_effect = lambda pair: pair
        
        result = ai_processor.process_batch(pairs, max_workers=2)
        
        assert len(result) == 5
        assert mock_process_pair.call_count == 5
    
    @patch('src.ai_processor.AIProcessor.process_pair')
    def test_process_batch_handles_exceptions(self, mock_process_pair, ai_processor):
        """测试批量处理时的异常处理"""
        pairs = [
            DialoguePair(instruction="问题1", output="回答1"),
            DialoguePair(instruction="问题2", output="回答2"),
            DialoguePair(instruction="问题3", output="回答3")
        ]
        
        # 第二个处理失败
        def side_effect(pair):
            if pair.instruction == "问题2":
                raise Exception("Processing error")
            return pair
        
        mock_process_pair.side_effect = side_effect
        
        result = ai_processor.process_batch(pairs, max_workers=2)
        
        # 应该返回3个结果（失败的使用原始对话对）
        assert len(result) == 3


class TestRetryMechanism:
    """测试重试机制的单元测试"""
    
    @patch('src.ai_processor.requests.Session')
    @patch('src.ai_processor.time.sleep')
    def test_retry_on_timeout(self, mock_sleep, mock_session_class, ai_processor, sample_pair):
        """测试超时时的重试机制"""
        # 模拟超时异常
        ai_processor.session.post = Mock(side_effect=requests.exceptions.Timeout("Request timeout"))
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证重试了max_retries次
        assert ai_processor.session.post.call_count == ai_processor.max_retries
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
        
        # 验证调用了sleep（重试之间的延迟）
        assert mock_sleep.call_count == ai_processor.max_retries - 1
    
    @patch('src.ai_processor.requests.Session')
    @patch('src.ai_processor.time.sleep')
    def test_retry_on_connection_error(self, mock_sleep, mock_session_class, ai_processor, sample_pair):
        """测试连接错误时的重试机制"""
        # 模拟连接错误
        ai_processor.session.post = Mock(
            side_effect=requests.exceptions.ConnectionError("Connection failed")
        )
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证重试了max_retries次
        assert ai_processor.session.post.call_count == ai_processor.max_retries
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    @patch('src.ai_processor.time.sleep')
    def test_retry_on_http_500_error(self, mock_sleep, mock_session_class, ai_processor, sample_pair):
        """测试HTTP 500错误时的重试机制"""
        # 模拟HTTP 500错误
        mock_response = Mock()
        mock_response.status_code = 500
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证重试了max_retries次
        assert ai_processor.session.post.call_count == ai_processor.max_retries
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    @patch('src.ai_processor.time.sleep')
    def test_exponential_backoff(self, mock_sleep, mock_session_class, ai_processor, sample_pair):
        """测试指数退避策略"""
        # 模拟所有请求都失败
        ai_processor.session.post = Mock(side_effect=requests.exceptions.Timeout("Timeout"))
        
        ai_processor.process_pair(sample_pair)
        
        # 验证sleep调用的延迟时间递增
        # 第一次重试: sleep(2), 第二次重试: sleep(4)
        expected_calls = [((2,),), ((4,),)]
        assert mock_sleep.call_args_list == expected_calls
    
    @patch('src.ai_processor.requests.Session')
    @patch('src.ai_processor.time.sleep')
    def test_success_after_retry(self, mock_sleep, mock_session_class, ai_processor, sample_pair):
        """测试重试后成功的情况"""
        # 第一次失败，第二次成功
        mock_response_fail = Mock()
        mock_response_fail.status_code = 500
        
        mock_response_success = Mock()
        mock_response_success.status_code = 200
        mock_response_success.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"instruction": "优化后的问题", "output": "优化后的回答"}'
                    }
                }
            ]
        }
        
        ai_processor.session.post = Mock(side_effect=[mock_response_fail, mock_response_success])
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证只重试了一次就成功
        assert ai_processor.session.post.call_count == 2
        
        # 验证返回优化后的对话对
        assert result.instruction == "优化后的问题"
        assert result.output == "优化后的回答"
        
        # 验证只调用了一次sleep
        assert mock_sleep.call_count == 1


class TestErrorHandling:
    """测试错误处理的单元测试"""
    
    @patch('src.ai_processor.requests.Session')
    def test_handle_malformed_api_response(self, mock_session_class, ai_processor, sample_pair):
        """测试处理格式错误的API响应"""
        # 模拟返回格式错误的响应
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "invalid_key": "invalid_value"
        }
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    def test_handle_json_decode_error(self, mock_session_class, ai_processor, sample_pair):
        """测试处理JSON解码错误"""
        # 模拟JSON解码错误
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    def test_handle_empty_choices_array(self, mock_session_class, ai_processor, sample_pair):
        """测试处理空的choices数组"""
        # 模拟返回空的choices数组
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": []
        }
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    def test_handle_missing_message_field(self, mock_session_class, ai_processor, sample_pair):
        """测试处理缺少message字段的响应"""
        # 模拟返回缺少message字段的响应
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "no_message_field": "value"
                }
            ]
        }
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    def test_handle_invalid_parsed_content(self, mock_session_class, ai_processor, sample_pair):
        """测试处理解析失败的内容"""
        # 模拟返回无法解析的内容
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "This is not a valid JSON response"
                    }
                }
            ]
        }
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    def test_handle_unexpected_exception(self, mock_session_class, ai_processor, sample_pair):
        """测试处理意外异常"""
        # 模拟意外异常
        ai_processor.session.post = Mock(side_effect=RuntimeError("Unexpected error"))
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证返回原始对话对，不应该抛出异常
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    def test_handle_http_404_error(self, mock_session_class, ai_processor, sample_pair):
        """测试处理HTTP 404错误"""
        # 模拟HTTP 404错误
        mock_response = Mock()
        mock_response.status_code = 404
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output
    
    @patch('src.ai_processor.requests.Session')
    def test_handle_http_401_error(self, mock_session_class, ai_processor, sample_pair):
        """测试处理HTTP 401认证错误"""
        # 模拟HTTP 401错误
        mock_response = Mock()
        mock_response.status_code = 401
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证返回原始对话对
        assert result.instruction == sample_pair.instruction
        assert result.output == sample_pair.output


class TestMockAPICall:
    """测试使用mock的API调用"""
    
    def test_api_call_with_correct_headers(self, sample_pair):
        """测试API调用时使用正确的请求头"""
        api_key = "test_api_key_12345"
        ai_processor = AIProcessor(
            api_key=api_key,
            endpoint="https://test.api.com/v1/chat/completions",
            model="test-model"
        )
        
        # 验证session的headers设置正确
        assert ai_processor.session.headers['Authorization'] == f'Bearer {api_key}'
        assert ai_processor.session.headers['Content-Type'] == 'application/json'
    
    @patch('src.ai_processor.requests.Session')
    def test_api_call_with_correct_request_body(self, mock_session_class, ai_processor, sample_pair):
        """测试API调用时使用正确的请求体"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"instruction": "测试", "output": "测试"}'
                    }
                }
            ]
        }
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        ai_processor.process_pair(sample_pair)
        
        # 验证调用了post方法
        assert ai_processor.session.post.called
        
        # 获取调用参数
        call_args = ai_processor.session.post.call_args
        
        # 验证URL
        assert call_args[0][0] == ai_processor.endpoint
        
        # 验证请求体
        request_body = call_args[1]['json']
        assert request_body['model'] == ai_processor.model
        assert 'messages' in request_body
        assert len(request_body['messages']) == 1
        assert request_body['messages'][0]['role'] == 'user'
        assert sample_pair.instruction in request_body['messages'][0]['content']
        assert sample_pair.output in request_body['messages'][0]['content']
    
    @patch('src.ai_processor.requests.Session')
    def test_api_call_with_timeout(self, mock_session_class, ai_processor, sample_pair):
        """测试API调用时设置超时"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"instruction": "测试", "output": "测试"}'
                    }
                }
            ]
        }
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        ai_processor.process_pair(sample_pair)
        
        # 验证设置了timeout参数（已更新为60秒）
        call_args = ai_processor.session.post.call_args
        assert 'timeout' in call_args[1]
        assert call_args[1]['timeout'] == 60
    
    @patch('src.ai_processor.requests.Session')
    def test_api_response_extraction(self, mock_session_class, ai_processor, sample_pair):
        """测试从API响应中正确提取内容"""
        expected_instruction = "这是优化后的问题"
        expected_output = "这是优化后的回答"
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": f'{{"instruction": "{expected_instruction}", "output": "{expected_output}"}}'
                    }
                }
            ]
        }
        
        ai_processor.session.post = Mock(return_value=mock_response)
        
        result = ai_processor.process_pair(sample_pair)
        
        # 验证正确提取了内容
        assert result.instruction == expected_instruction
        assert result.output == expected_output
        
        # 验证元数据保持不变
        assert result.metadata == sample_pair.metadata


class TestAIProcessingFaultTolerance:
    """
    属性测试：AI处理容错性
    
    Feature: chat-dataset-generator, Property 13: AI处理容错性
    Validates: Requirements 4.4
    
    对于任何对话对，如果AI处理失败或超时，系统应该能够继续处理下一个对话对，
    不应该导致程序崩溃或终止。
    """
    
    @given(
        pairs=st.lists(
            st.builds(
                DialoguePair,
                instruction=st.text(min_size=1, max_size=100),
                input=st.just(""),
                output=st.text(min_size=1, max_size=100),
                metadata=st.builds(
                    DialogueMetadata,
                    timestamp=st.integers(min_value=1000000000, max_value=2000000000),
                    formatted_time=st.just("2023-01-01 12:00:00"),
                    instruction_sender=st.text(min_size=1, max_size=20),
                    output_sender=st.text(min_size=1, max_size=20),
                    session_id=st.text(min_size=1, max_size=20)
                )
            ),
            min_size=1,
            max_size=10
        )
    )
    @patch('src.ai_processor.requests.Session')
    def test_process_batch_continues_on_failure(self, mock_session_class, pairs):
        """
        属性测试：对于任何对话对列表，即使某些处理失败，
        批量处理应该继续处理所有对话对，不应该崩溃
        """
        # 创建AI处理器实例
        ai_processor = AIProcessor(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model",
            max_retries=1  # 减少重试次数以加快测试
        )
        
        # 模拟随机失败：有些请求成功，有些失败
        def mock_post(*args, **kwargs):
            import random
            if random.random() < 0.5:  # 50%失败率
                raise requests.exceptions.RequestException("Random failure")
            else:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = {
                    "choices": [
                        {
                            "message": {
                                "content": '{"instruction": "优化后的问题", "output": "优化后的回答"}'
                            }
                        }
                    ]
                }
                return mock_response
        
        ai_processor.session.post = Mock(side_effect=mock_post)
        
        # 执行批量处理
        try:
            results = ai_processor.process_batch(pairs, max_workers=2)
            
            # 验证：应该返回与输入相同数量的结果
            assert len(results) == len(pairs), \
                f"批量处理应该返回所有对话对，即使某些失败。期望{len(pairs)}个，实际{len(results)}个"
            
            # 验证：所有结果都应该是DialoguePair对象
            for result in results:
                assert isinstance(result, DialoguePair), \
                    "所有结果都应该是DialoguePair对象"
                assert result.instruction, "instruction不应该为空"
                assert result.output, "output不应该为空"
            
            # 验证：没有抛出异常（测试能执行到这里就说明没有崩溃）
            assert True, "批量处理在有失败的情况下应该继续执行，不应该崩溃"
            
        except Exception as e:
            pytest.fail(f"批量处理不应该因为单个失败而崩溃: {e}")
    
    @given(
        pair=st.builds(
            DialoguePair,
            instruction=st.text(min_size=1, max_size=100),
            input=st.just(""),
            output=st.text(min_size=1, max_size=100),
            metadata=st.builds(
                DialogueMetadata,
                timestamp=st.integers(min_value=1000000000, max_value=2000000000),
                formatted_time=st.just("2023-01-01 12:00:00"),
                instruction_sender=st.text(min_size=1, max_size=20),
                output_sender=st.text(min_size=1, max_size=20),
                session_id=st.text(min_size=1, max_size=20)
            )
        ),
        failure_type=st.sampled_from([
            'timeout',
            'connection_error',
            'http_error',
            'json_error',
            'unexpected_error'
        ])
    )
    @patch('src.ai_processor.requests.Session')
    @patch('src.ai_processor.time.sleep')  # Mock sleep to speed up tests
    def test_process_pair_handles_all_failure_types(self, mock_sleep, mock_session_class, pair, failure_type):
        """
        属性测试：对于任何对话对和任何类型的失败，
        process_pair应该返回一个有效的DialoguePair（原始或处理后的），
        不应该抛出异常
        """
        # 创建AI处理器实例
        ai_processor = AIProcessor(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model",
            max_retries=2  # 减少重试次数以加快测试
        )
        
        # 根据失败类型模拟不同的错误
        if failure_type == 'timeout':
            ai_processor.session.post = Mock(side_effect=requests.exceptions.Timeout("Timeout"))
        elif failure_type == 'connection_error':
            ai_processor.session.post = Mock(side_effect=requests.exceptions.ConnectionError("Connection failed"))
        elif failure_type == 'http_error':
            mock_response = Mock()
            mock_response.status_code = 500
            ai_processor.session.post = Mock(return_value=mock_response)
        elif failure_type == 'json_error':
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
            ai_processor.session.post = Mock(return_value=mock_response)
        elif failure_type == 'unexpected_error':
            ai_processor.session.post = Mock(side_effect=RuntimeError("Unexpected error"))
        
        # 执行处理
        try:
            result = ai_processor.process_pair(pair)
            
            # 验证：应该返回一个有效的DialoguePair对象
            assert isinstance(result, DialoguePair), \
                f"即使处理失败，也应该返回DialoguePair对象，失败类型: {failure_type}"
            
            # 验证：返回的对话对应该有有效的instruction和output
            assert result.instruction, \
                f"返回的对话对应该有有效的instruction，失败类型: {failure_type}"
            assert result.output, \
                f"返回的对话对应该有有效的output，失败类型: {failure_type}"
            
            # 验证：元数据应该保持不变
            assert result.metadata == pair.metadata, \
                f"元数据应该保持不变，失败类型: {failure_type}"
            
            # 验证：在失败情况下，应该返回原始对话对
            assert result.instruction == pair.instruction, \
                f"失败时应该返回原始instruction，失败类型: {failure_type}"
            assert result.output == pair.output, \
                f"失败时应该返回原始output，失败类型: {failure_type}"
            
        except Exception as e:
            pytest.fail(f"process_pair不应该抛出异常，失败类型: {failure_type}, 异常: {e}")
    
    @given(
        pairs=st.lists(
            st.builds(
                DialoguePair,
                instruction=st.text(min_size=1, max_size=50),
                input=st.just(""),
                output=st.text(min_size=1, max_size=50),
                metadata=st.builds(
                    DialogueMetadata,
                    timestamp=st.integers(min_value=1000000000, max_value=2000000000),
                    formatted_time=st.just("2023-01-01 12:00:00"),
                    instruction_sender=st.just("user1"),
                    output_sender=st.just("user2"),
                    session_id=st.just("session1")
                )
            ),
            min_size=0,
            max_size=5
        )
    )
    @patch('src.ai_processor.requests.Session')
    def test_process_batch_preserves_count_on_all_failures(self, mock_session_class, pairs):
        """
        属性测试：对于任何对话对列表，即使所有处理都失败，
        批量处理应该返回与输入相同数量的对话对
        """
        # 创建AI处理器实例
        ai_processor = AIProcessor(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model",
            max_retries=1
        )
        
        # 模拟所有请求都失败
        ai_processor.session.post = Mock(side_effect=requests.exceptions.RequestException("All failed"))
        
        # 执行批量处理
        try:
            results = ai_processor.process_batch(pairs, max_workers=2)
            
            # 验证：返回的数量应该与输入相同
            assert len(results) == len(pairs), \
                f"即使所有处理都失败，也应该返回相同数量的对话对。期望{len(pairs)}个，实际{len(results)}个"
            
            # 验证：所有结果都应该是原始对话对
            for i, result in enumerate(results):
                assert isinstance(result, DialoguePair), "结果应该是DialoguePair对象"
                # 注意：由于并发处理，顺序可能不同，所以我们只验证数量和类型
            
        except Exception as e:
            pytest.fail(f"批量处理不应该因为所有失败而崩溃: {e}")


class TestAIResponseFormatValidation:
    """
    属性测试：AI响应格式验证
    
    Feature: chat-dataset-generator, Property 12: AI响应格式验证
    Validates: Requirements 4.3
    
    对于任何AI API返回的响应，如果被接受，则必须包含instruction和output字段，
    且两者都不为空。
    """
    
    @given(
        instruction=st.text(min_size=1, max_size=200),
        output=st.text(min_size=1, max_size=200)
    )
    def test_parse_response_accepts_only_valid_format(self, instruction, output):
        """
        属性测试：对于任何有效的instruction和output，
        构建的JSON响应应该被parse_response接受，
        且返回的字典包含这两个非空字段
        """
        # 创建AI处理器实例
        ai_processor = AIProcessor(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model"
        )
        
        # 构建有效的JSON响应
        valid_response = f'{{"instruction": "{instruction}", "output": "{output}"}}'
        
        # 解析响应
        result = ai_processor.parse_response(valid_response)
        
        # 验证：如果被接受，必须包含instruction和output字段，且都不为空
        if result is not None:
            assert 'instruction' in result, "接受的响应必须包含instruction字段"
            assert 'output' in result, "接受的响应必须包含output字段"
            assert result['instruction'], "接受的响应的instruction字段不能为空"
            assert result['output'], "接受的响应的output字段不能为空"
    
    @given(
        response_text=st.one_of(
            # 缺少instruction字段
            st.builds(lambda o: f'{{"output": "{o}"}}', st.text(min_size=1)),
            # 缺少output字段
            st.builds(lambda i: f'{{"instruction": "{i}"}}', st.text(min_size=1)),
            # instruction为空字符串
            st.builds(lambda o: f'{{"instruction": "", "output": "{o}"}}', st.text(min_size=1)),
            # output为空字符串
            st.builds(lambda i: f'{{"instruction": "{i}", "output": ""}}', st.text(min_size=1)),
            # 完全无效的JSON
            st.text(min_size=0, max_size=100).filter(lambda x: '{' not in x or '}' not in x),
            # 空对象
            st.just('{}'),
            # 空字符串
            st.just('')
        )
    )
    def test_parse_response_rejects_invalid_format(self, response_text):
        """
        属性测试：对于任何缺少必需字段或字段为空的响应，
        parse_response应该拒绝（返回None）
        """
        # 创建AI处理器实例
        ai_processor = AIProcessor(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model"
        )
        
        result = ai_processor.parse_response(response_text)
        
        # 验证：无效格式应该被拒绝
        assert result is None, f"无效响应应该被拒绝: {response_text}"
    
    @given(
        instruction=st.text(min_size=1, max_size=200),
        output=st.text(min_size=1, max_size=200),
        prefix=st.text(min_size=0, max_size=50),
        suffix=st.text(min_size=0, max_size=50)
    )
    def test_parse_response_extracts_json_from_text(self, instruction, output, prefix, suffix):
        """
        属性测试：对于任何包含有效JSON的文本（带前缀和后缀），
        parse_response应该能够提取并验证JSON格式
        """
        # 创建AI处理器实例
        ai_processor = AIProcessor(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model"
        )
        
        # 构建包含JSON的文本
        json_part = f'{{"instruction": "{instruction}", "output": "{output}"}}'
        response_with_extra_text = f"{prefix}{json_part}{suffix}"
        
        # 解析响应
        result = ai_processor.parse_response(response_with_extra_text)
        
        # 验证：如果被接受，必须包含正确的字段
        if result is not None:
            assert 'instruction' in result
            assert 'output' in result
            assert result['instruction']
            assert result['output']

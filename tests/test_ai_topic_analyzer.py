"""
AI主题分析器单元测试和属性测试

测试AITopicAnalyzer类的核心功能，包括提示词构建、响应解析、
单个主题分析和批量分析等功能。
"""

import pytest
import json
import requests
from unittest.mock import Mock, patch
from hypothesis import given, strategies as st, settings
from src.ai_topic_analyzer import AITopicAnalyzer
from src.data_models import TopicGroup, Message, DialoguePair, DialogueMetadata


@pytest.fixture
def ai_analyzer():
    """创建AI主题分析器实例"""
    return AITopicAnalyzer(
        api_key="test_api_key",
        endpoint="https://test.api.com/v1/chat/completions",
        model="test-model",
        max_retries=3
    )


@pytest.fixture
def sample_topic():
    """创建示例主题组"""
    messages = [
        Message(
            local_id=1,
            create_time=1704067200,
            formatted_time="2024-01-01 10:00:00",
            type="text",
            local_type=1,
            content="你好，周末有空吗？",
            is_send=1,
            sender_display_name="用户1",
        ),
        Message(
            local_id=2,
            create_time=1704067260,
            formatted_time="2024-01-01 10:01:00",
            type="text",
            local_type=1,
            content="有空啊，怎么了？",
            is_send=0,
            sender_display_name="用户2",
        ),
        Message(
            local_id=3,
            create_time=1704067320,
            formatted_time="2024-01-01 10:02:00",
            type="text",
            local_type=1,
            content="一起去图书馆学习吧",
            is_send=1,
            sender_display_name="用户1",
        )
    ]
    
    return TopicGroup(
        topic_id="topic_20240101_100000",
        messages=messages,
        start_time=1704067200,
        end_time=1704067320,
        message_count=3,
        formatted_start_time="2024-01-01 10:00:00",
        formatted_end_time="2024-01-01 10:02:00"
    )


class TestBuildAnalysisPrompt:
    """测试分析提示词构建功能"""
    
    def test_build_prompt_contains_messages(self, ai_analyzer, sample_topic):
        """测试提示词包含所有消息内容"""
        prompt = ai_analyzer.build_analysis_prompt(sample_topic)
        
        # 验证包含所有消息内容
        for msg in sample_topic.messages:
            assert msg.content in prompt
    
    def test_build_prompt_contains_requirements(self, ai_analyzer, sample_topic):
        """测试提示词包含提炼要求"""
        prompt = ai_analyzer.build_analysis_prompt(sample_topic)
        
        assert "提炼要求" in prompt
        assert "JSON数组格式" in prompt
        assert "instruction" in prompt
        assert "output" in prompt
    
    def test_build_prompt_identifies_sender(self, ai_analyzer, sample_topic):
        """测试提示词正确标识发送者"""
        prompt = ai_analyzer.build_analysis_prompt(sample_topic)
        
        # 用户1的消息应该标记为"我"
        assert "我: 你好，周末有空吗？" in prompt
        # 对方消息应该使用匿名角色，不暴露昵称
        assert "对方: 有空啊，怎么了？" in prompt
        assert "用户2" not in prompt
        assert "隐私和平台中立要求" in prompt


class TestParseAnalysisResponse:
    """测试响应解析功能"""
    
    def test_parse_valid_json_array(self, ai_analyzer):
        """测试解析有效的JSON数组响应"""
        response = '''[
            {"instruction": "周末有空吗？", "output": "有空啊"},
            {"instruction": "去图书馆学习怎么样？", "output": "好的，一起去"}
        ]'''
        result = ai_analyzer.parse_analysis_response(response)
        
        assert len(result) == 2
        assert result[0]['instruction'] == "周末有空吗？"
        assert result[0]['output'] == "有空啊"
        assert result[1]['instruction'] == "去图书馆学习怎么样？"
        assert result[1]['output'] == "好的，一起去"
    
    def test_parse_json_with_extra_text(self, ai_analyzer):
        """测试解析包含额外文本的JSON数组响应"""
        response = '''这是提炼结果：
        [
            {"instruction": "问题1", "output": "回答1"},
            {"instruction": "问题2", "output": "回答2"}
        ]
        希望对你有帮助。'''
        result = ai_analyzer.parse_analysis_response(response)
        
        assert len(result) == 2
        assert result[0]['instruction'] == "问题1"
        assert result[1]['output'] == "回答2"
    
    def test_parse_invalid_json(self, ai_analyzer):
        """测试解析无效的JSON响应"""
        response = 'This is not a valid JSON array'
        result = ai_analyzer.parse_analysis_response(response)
        
        assert result == []
    
    def test_parse_json_missing_fields(self, ai_analyzer):
        """测试解析缺少必需字段的JSON"""
        response = '[{"instruction": "问题1"}]'
        result = ai_analyzer.parse_analysis_response(response)
        
        assert result == []
    
    def test_parse_json_with_empty_fields(self, ai_analyzer):
        """测试解析包含空字段的JSON，应该过滤掉"""
        response = '''[
            {"instruction": "", "output": "回答1"},
            {"instruction": "问题2", "output": ""},
            {"instruction": "问题3", "output": "回答3"}
        ]'''
        result = ai_analyzer.parse_analysis_response(response)
        
        # 只有第三个是有效的
        assert len(result) == 1
        assert result[0]['instruction'] == "问题3"
    
    def test_parse_non_array_json(self, ai_analyzer):
        """测试解析非数组的JSON"""
        response = '{"instruction": "问题", "output": "回答"}'
        result = ai_analyzer.parse_analysis_response(response)
        
        assert result == []


class TestAIResultFormatValidation:
    """
    属性测试：AI提炼结果格式验证
    
    Feature: chat-dataset-generator, Property 10: AI提炼结果格式验证
    Validates: Requirements 4.4, 4.5
    
    对于任何AI返回的主题分析结果，如果被接受，则必须是一个列表，
    且每个元素都包含instruction和output字段，两者都不为空。
    """
    
    @given(
        pairs=st.lists(
            st.builds(
                lambda i, o: {"instruction": i, "output": o},
                i=st.text(min_size=1, max_size=200),
                o=st.text(min_size=1, max_size=200)
            ),
            min_size=1,
            max_size=10
        )
    )
    @settings(max_examples=100)
    def test_parse_accepts_only_valid_format(self, pairs):
        """
        属性测试：对于任何有效的instruction和output对列表，
        构建的JSON响应应该被parse_analysis_response接受，
        且返回的列表中每个元素都包含这两个非空字段
        """
        # 创建AI分析器实例
        ai_analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model"
        )
        
        # 构建有效的JSON数组响应
        valid_response = json.dumps(pairs)
        
        # 解析响应
        result = ai_analyzer.parse_analysis_response(valid_response)
        
        # 验证：如果被接受，必须是列表
        assert isinstance(result, list), "接受的响应必须是列表"
        
        # 验证：列表不为空
        assert len(result) > 0, "接受的响应列表不应该为空"
        
        # 验证：每个元素都包含instruction和output字段，且都不为空
        for item in result:
            assert isinstance(item, dict), "每个元素必须是字典"
            assert 'instruction' in item, "每个元素必须包含instruction字段"
            assert 'output' in item, "每个元素必须包含output字段"
            assert item['instruction'], "instruction字段不能为空"
            assert item['output'], "output字段不能为空"
    
    @given(
        response_text=st.one_of(
            # 缺少instruction字段
            st.builds(lambda o: f'[{{"output": "{o}"}}]', st.text(min_size=1)),
            # 缺少output字段
            st.builds(lambda i: f'[{{"instruction": "{i}"}}]', st.text(min_size=1)),
            # instruction为空字符串
            st.builds(lambda o: f'[{{"instruction": "", "output": "{o}"}}]', st.text(min_size=1)),
            # output为空字符串
            st.builds(lambda i: f'[{{"instruction": "{i}", "output": ""}}]', st.text(min_size=1)),
            # 完全无效的JSON
            st.text(min_size=0, max_size=100).filter(lambda x: '[' not in x or ']' not in x),
            # 空数组
            st.just('[]'),
            # 非数组JSON对象
            st.just('{"instruction": "问题", "output": "回答"}'),
            # 空字符串
            st.just('')
        )
    )
    @settings(max_examples=100)
    def test_parse_rejects_invalid_format(self, response_text):
        """
        属性测试：对于任何缺少必需字段、字段为空或非数组的响应，
        parse_analysis_response应该拒绝（返回空列表）
        """
        # 创建AI分析器实例
        ai_analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model"
        )
        
        result = ai_analyzer.parse_analysis_response(response_text)
        
        # 验证：无效格式应该被拒绝（返回空列表）
        assert result == [], f"无效响应应该被拒绝: {response_text}"
    
    @given(
        pairs=st.lists(
            st.builds(
                lambda i, o: {"instruction": i, "output": o},
                i=st.text(min_size=1, max_size=200),
                o=st.text(min_size=1, max_size=200)
            ),
            min_size=1,
            max_size=10
        ),
        prefix=st.text(min_size=0, max_size=50),
        suffix=st.text(min_size=0, max_size=50)
    )
    @settings(max_examples=100)
    def test_parse_extracts_json_from_text(self, pairs, prefix, suffix):
        """
        属性测试：对于任何包含有效JSON数组的文本（带前缀和后缀），
        parse_analysis_response应该能够提取并验证JSON格式
        """
        # 创建AI分析器实例
        ai_analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model"
        )
        
        # 构建包含JSON的文本
        json_part = json.dumps(pairs)
        response_with_extra_text = f"{prefix}{json_part}{suffix}"
        
        # 解析响应
        result = ai_analyzer.parse_analysis_response(response_with_extra_text)
        
        # 验证：如果被接受，必须包含正确的字段
        if len(result) > 0:
            for item in result:
                assert 'instruction' in item
                assert 'output' in item
                assert item['instruction']
                assert item['output']


class TestTopicExtractionDataIndependence:
    """
    属性测试：主题提炼数据独立性
    
    Feature: chat-dataset-generator, Property 18: 主题提炼数据独立性
    Validates: Requirements 8.5
    
    对于任何从单个主题提炼出的多条训练数据，每条数据都应该具有不同的instruction或output，
    确保独立的训练价值。
    """
    
    @given(
        pairs=st.lists(
            st.builds(
                lambda i, o: {"instruction": i, "output": o},
                i=st.text(min_size=1, max_size=200),
                o=st.text(min_size=1, max_size=200)
            ),
            min_size=2,
            max_size=10,
            unique_by=lambda x: (x['instruction'], x['output'])  # 确保生成的数据是唯一的
        )
    )
    @settings(max_examples=100)
    def test_unique_data_maintains_independence(self, pairs):
        """
        属性测试：对于任何从AI返回的唯一训练数据列表，
        解析后应该保持数据的独立性（不会引入重复）
        """
        # 创建AI分析器实例
        ai_analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model"
        )
        
        # 构建有效的JSON数组响应
        valid_response = json.dumps(pairs)
        
        # 解析响应
        result = ai_analyzer.parse_analysis_response(valid_response)
        
        # 验证：解析应该成功
        assert isinstance(result, list)
        assert len(result) == len(pairs), "解析后的数据数量应该与输入相同"
        
        # 如果返回了多条数据，验证它们保持独立性
        if len(result) >= 2:
            # 检查每对数据，确保它们不完全相同
            for i in range(len(result)):
                for j in range(i + 1, len(result)):
                    pair_i = result[i]
                    pair_j = result[j]
                    
                    # 验证：两条数据不应该同时具有相同的instruction和output
                    # 至少有一个字段应该不同，以确保独立的训练价值
                    assert not (pair_i['instruction'] == pair_j['instruction'] and 
                               pair_i['output'] == pair_j['output']), \
                        f"发现完全相同的训练数据对：{pair_i} 和 {pair_j}，违反了数据独立性原则"
    
    @given(
        topic=st.builds(
            TopicGroup,
            topic_id=st.text(min_size=5, max_size=30, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_-')),
            messages=st.lists(
                st.builds(
                    Message,
                    local_id=st.integers(min_value=1, max_value=1000000),
                    create_time=st.integers(min_value=1704067200, max_value=1735689600),
                    formatted_time=st.just("2024-01-01 10:00:00"),
                    type=st.just("text"),
                    local_type=st.just(1),
                    content=st.text(min_size=1, max_size=100),
                    is_send=st.integers(min_value=0, max_value=1),
                    sender_display_name=st.text(min_size=1, max_size=20),
                ),
                min_size=3,
                max_size=10
            ),
            start_time=st.integers(min_value=1704067200, max_value=1735689600),
            end_time=st.integers(min_value=1704067200, max_value=1735689600),
            message_count=st.integers(min_value=3, max_value=10),
            formatted_start_time=st.just("2024-01-01 10:00:00"),
            formatted_end_time=st.just("2024-01-01 10:10:00")
        )
    )
    @settings(max_examples=100, deadline=None)
    def test_analyze_topic_returns_independent_data(self, topic):
        """
        属性测试：对于任何主题组，如果analyze_topic返回多条数据，
        这些数据应该具有独立性（不完全相同）
        """
        # 创建AI分析器实例，使用mock来模拟返回多条数据
        ai_analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model",
            max_retries=1
        )
        
        # Mock AI响应，返回多条数据
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps([
                            {"instruction": "问题1", "output": "回答1"},
                            {"instruction": "问题2", "output": "回答2"},
                            {"instruction": "问题3", "output": "回答3"}
                        ])
                    }
                }
            ]
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            # 分析主题
            result = ai_analyzer.analyze_topic(topic)
            
            # 如果返回了多条数据
            if len(result) >= 2:
                # 检查每对数据，确保它们不完全相同
                for i in range(len(result)):
                    for j in range(i + 1, len(result)):
                        pair_i = result[i]
                        pair_j = result[j]
                        
                        # 验证：两条数据不应该同时具有相同的instruction和output
                        assert not (pair_i.instruction == pair_j.instruction and 
                                   pair_i.output == pair_j.output), \
                            f"发现完全相同的DialoguePair：{pair_i} 和 {pair_j}，违反了数据独立性原则"
    
    @given(
        duplicate_pairs=st.lists(
            st.builds(
                lambda i, o: {"instruction": i, "output": o},
                i=st.text(min_size=1, max_size=50),
                o=st.text(min_size=1, max_size=50)
            ),
            min_size=1,
            max_size=3
        ).flatmap(lambda pairs: st.just(pairs + pairs))  # 创建重复的数据
    )
    @settings(max_examples=100)
    def test_parse_detects_duplicate_data(self, duplicate_pairs):
        """
        属性测试：对于任何包含完全重复数据的响应，
        系统应该能够识别这些重复（虽然parse_analysis_response不过滤重复，
        但我们验证它能正确解析，后续可以在更高层过滤）
        """
        # 创建AI分析器实例
        ai_analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://test.api.com",
            model="test-model"
        )
        
        # 构建包含重复数据的JSON响应
        response = json.dumps(duplicate_pairs)
        
        # 解析响应
        result = ai_analyzer.parse_analysis_response(response)
        
        # 验证：解析应该成功
        assert isinstance(result, list)
        
        # 如果有结果，检查是否存在重复
        if len(result) >= 2:
            # 统计完全相同的数据对
            seen = set()
            duplicates_found = False
            
            for item in result:
                key = (item['instruction'], item['output'])
                if key in seen:
                    duplicates_found = True
                    break
                seen.add(key)
            
            # 由于我们故意创建了重复数据，应该能检测到
            # 这个测试验证了我们能够识别重复数据
            # 实际的去重逻辑应该在更高层实现
            assert duplicates_found or len(result) == 1, \
                "应该能够检测到重复的训练数据"


class TestAnalyzeTopicWithMock:
    """测试analyze_topic方法（使用mock）"""
    
    def test_analyze_topic_success(self, ai_analyzer, sample_topic):
        """测试成功分析主题并提炼多条数据"""
        # Mock AI响应
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps([
                            {"instruction": "周末有空吗？", "output": "有空啊，怎么了？"},
                            {"instruction": "去图书馆学习怎么样？", "output": "好的，一起去"}
                        ])
                    }
                }
            ]
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回结果
            assert len(result) == 2
            assert isinstance(result[0], DialoguePair)
            assert result[0].instruction == "周末有空吗？"
            assert result[0].output == "有空啊，怎么了？"
            assert result[1].instruction == "去图书馆学习怎么样？"
            assert result[1].output == "好的，一起去"
            
            # 验证元数据
            assert result[0].metadata.topic_id == sample_topic.topic_id
            assert result[0].metadata.source == "topic_analysis"
    
    def test_analyze_topic_api_failure(self, ai_analyzer, sample_topic):
        """测试API调用失败时返回空列表"""
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=500,
                json=lambda: {"error": "Internal Server Error"}
            )
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
            
            # 验证重试了max_retries次
            assert mock_post.call_count == ai_analyzer.max_retries
    
    def test_analyze_topic_timeout(self, ai_analyzer, sample_topic):
        """测试请求超时时的处理"""
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.side_effect = requests.exceptions.Timeout("Request timeout")
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
            
            # 验证重试了max_retries次
            assert mock_post.call_count == ai_analyzer.max_retries
    
    def test_analyze_topic_network_error(self, ai_analyzer, sample_topic):
        """测试网络错误时的处理"""
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.side_effect = requests.exceptions.ConnectionError("Network error")
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
            
            # 验证重试了max_retries次
            assert mock_post.call_count == ai_analyzer.max_retries
    
    def test_analyze_topic_invalid_response_format(self, ai_analyzer, sample_topic):
        """测试AI返回无效格式时的处理"""
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": "这不是有效的JSON格式"
                    }
                }
            ]
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
    
    def test_analyze_topic_empty_response(self, ai_analyzer, sample_topic):
        """测试AI返回空数组时的处理"""
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": "[]"
                    }
                }
            ]
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
    
    def test_analyze_topic_multiple_data_from_single_topic(self, ai_analyzer, sample_topic):
        """测试从一个主题提炼多条数据的场景"""
        # Mock AI响应，返回5条数据
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps([
                            {"instruction": "问题1", "output": "回答1"},
                            {"instruction": "问题2", "output": "回答2"},
                            {"instruction": "问题3", "output": "回答3"},
                            {"instruction": "问题4", "output": "回答4"},
                            {"instruction": "问题5", "output": "回答5"}
                        ])
                    }
                }
            ]
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回5条数据
            assert len(result) == 5
            
            # 验证每条数据都是独立的DialoguePair
            for i, pair in enumerate(result, 1):
                assert isinstance(pair, DialoguePair)
                assert pair.instruction == f"问题{i}"
                assert pair.output == f"回答{i}"
                assert pair.metadata.topic_id == sample_topic.topic_id


class TestRetryMechanism:
    """测试重试机制"""
    
    def test_retry_on_rate_limit(self, ai_analyzer, sample_topic):
        """测试遇到限流时的重试机制"""
        # 前两次返回429，第三次成功
        mock_responses = [
            Mock(status_code=429, json=lambda: {"error": "Rate limit exceeded"}),
            Mock(status_code=429, json=lambda: {"error": "Rate limit exceeded"}),
            Mock(
                status_code=200,
                json=lambda: {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps([
                                    {"instruction": "测试问题", "output": "测试回答"}
                                ])
                            }
                        }
                    ]
                }
            )
        ]
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.side_effect = mock_responses
            
            with patch('time.sleep'):  # Mock sleep以加快测试
                result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证最终成功
            assert len(result) == 1
            assert result[0].instruction == "测试问题"
            
            # 验证调用了3次
            assert mock_post.call_count == 3
    
    def test_retry_on_server_error(self, ai_analyzer, sample_topic):
        """测试遇到服务器错误时的重试机制"""
        # 前两次返回500，第三次成功
        mock_responses = [
            Mock(status_code=500, json=lambda: {"error": "Internal Server Error"}),
            Mock(status_code=500, json=lambda: {"error": "Internal Server Error"}),
            Mock(
                status_code=200,
                json=lambda: {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps([
                                    {"instruction": "测试问题", "output": "测试回答"}
                                ])
                            }
                        }
                    ]
                }
            )
        ]
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.side_effect = mock_responses
            
            with patch('time.sleep'):  # Mock sleep以加快测试
                result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证最终成功
            assert len(result) == 1
            assert result[0].instruction == "测试问题"
            
            # 验证调用了3次
            assert mock_post.call_count == 3
    
    def test_retry_exhausted(self, ai_analyzer, sample_topic):
        """测试重试次数用尽后返回空列表"""
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=500,
                json=lambda: {"error": "Internal Server Error"}
            )
            
            with patch('time.sleep'):  # Mock sleep以加快测试
                result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
            
            # 验证调用了max_retries次
            assert mock_post.call_count == ai_analyzer.max_retries
    
    def test_exponential_backoff(self, ai_analyzer, sample_topic):
        """测试指数退避策略"""
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=500,
                json=lambda: {"error": "Internal Server Error"}
            )
            
            with patch('time.sleep') as mock_sleep:
                ai_analyzer.analyze_topic(sample_topic)
                
                # 验证sleep被调用，且时间递增
                # 第一次重试前: sleep(1 * 1) = 1秒
                # 第二次重试前: sleep(1 * 2) = 2秒
                assert mock_sleep.call_count == ai_analyzer.max_retries - 1
                
                # 验证sleep时间递增
                sleep_times = [call[0][0] for call in mock_sleep.call_args_list]
                for i in range(len(sleep_times) - 1):
                    assert sleep_times[i] < sleep_times[i + 1]


class TestAnalyzeBatchWithMock:
    """测试批量分析功能（使用mock）"""
    
    def test_analyze_batch_success(self, ai_analyzer):
        """测试批量分析成功"""
        # 创建多个主题
        topics = []
        for i in range(3):
            messages = [
                Message(
                    local_id=i * 10 + j,
                    create_time=1704067200 + i * 1000 + j * 60,
                    formatted_time=f"2024-01-01 10:{i:02d}:{j:02d}",
                    type="text",
                    local_type=1,
                    content=f"消息{i}-{j}",
                    is_send=j % 2,
                    sender_display_name=f"用户{j % 2 + 1}",
                )
                for j in range(3)
            ]
            
            topic = TopicGroup(
                topic_id=f"topic_{i}",
                messages=messages,
                start_time=1704067200 + i * 1000,
                end_time=1704067200 + i * 1000 + 120,
                message_count=3,
                formatted_start_time=f"2024-01-01 10:{i:02d}:00",
                formatted_end_time=f"2024-01-01 10:{i:02d}:02"
            )
            topics.append(topic)
        
        # Mock AI响应
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps([
                            {"instruction": "问题", "output": "回答"}
                        ])
                    }
                }
            ]
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            result = ai_analyzer.analyze_batch(topics, max_workers=2)
            
            # 验证返回3条数据（每个主题1条）
            assert len(result) == 3
            
            # 验证调用了3次API
            assert mock_post.call_count == 3
    
    def test_analyze_batch_partial_failure(self, ai_analyzer):
        """测试批量分析时部分失败的情况"""
        # 创建3个主题
        topics = []
        for i in range(3):
            messages = [
                Message(
                    local_id=i * 10 + j,
                    create_time=1704067200 + i * 1000 + j * 60,
                    formatted_time=f"2024-01-01 10:{i:02d}:{j:02d}",
                    type="text",
                    local_type=1,
                    content=f"消息{i}-{j}",
                    is_send=j % 2,
                    sender_display_name=f"用户{j % 2 + 1}",
                )
                for j in range(3)
            ]
            
            topic = TopicGroup(
                topic_id=f"topic_{i}",
                messages=messages,
                start_time=1704067200 + i * 1000,
                end_time=1704067200 + i * 1000 + 120,
                message_count=3,
                formatted_start_time=f"2024-01-01 10:{i:02d}:00",
                formatted_end_time=f"2024-01-01 10:{i:02d}:02"
            )
            topics.append(topic)
        
        # Mock AI响应：第一个成功，第二个失败，第三个成功
        success_response = Mock(
            status_code=200,
            json=lambda: {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps([
                                {"instruction": "问题", "output": "回答"}
                            ])
                        }
                    }
                ]
            }
        )
        
        failure_response = Mock(
            status_code=500,
            json=lambda: {"error": "Internal Server Error"}
        )
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            # 设置不同的响应
            mock_post.side_effect = [
                success_response,  # 第一个主题成功
                failure_response, failure_response, failure_response,  # 第二个主题失败（重试3次）
                success_response   # 第三个主题成功
            ]
            
            with patch('time.sleep'):  # Mock sleep以加快测试
                result = ai_analyzer.analyze_batch(topics, max_workers=1)
            
            # 验证返回2条数据（第一个和第三个主题成功）
            assert len(result) == 2
    
    def test_analyze_batch_with_progress_callback(self, ai_analyzer):
        """测试批量分析时的进度回调"""
        # 创建2个主题
        topics = []
        for i in range(2):
            messages = [
                Message(
                    local_id=i * 10 + j,
                    create_time=1704067200 + i * 1000 + j * 60,
                    formatted_time=f"2024-01-01 10:{i:02d}:{j:02d}",
                    type="text",
                    local_type=1,
                    content=f"消息{i}-{j}",
                    is_send=j % 2,
                    sender_display_name=f"用户{j % 2 + 1}",
                )
                for j in range(3)
            ]
            
            topic = TopicGroup(
                topic_id=f"topic_{i}",
                messages=messages,
                start_time=1704067200 + i * 1000,
                end_time=1704067200 + i * 1000 + 120,
                message_count=3,
                formatted_start_time=f"2024-01-01 10:{i:02d}:00",
                formatted_end_time=f"2024-01-01 10:{i:02d}:02"
            )
            topics.append(topic)
        
        # Mock AI响应
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps([
                            {"instruction": "问题", "output": "回答"}
                        ])
                    }
                }
            ]
        }
        
        # 记录进度回调
        progress_calls = []
        
        def progress_callback(completed, total):
            progress_calls.append((completed, total))
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            ai_analyzer.analyze_batch(topics, max_workers=1, progress_callback=progress_callback)
            
            # 验证进度回调被调用了2次
            assert len(progress_calls) == 2
            
            # 验证进度递增
            assert progress_calls[0] == (1, 2)
            assert progress_calls[1] == (2, 2)
    
    def test_analyze_batch_empty_topics(self, ai_analyzer):
        """测试空主题列表"""
        result = ai_analyzer.analyze_batch([], "account_user1")
        
        # 验证返回空列表
        assert result == []


class TestErrorHandling:
    """测试错误处理"""
    
    def test_handle_malformed_json_response(self, ai_analyzer, sample_topic):
        """测试处理格式错误的JSON响应"""
        mock_response = {
            "choices": [
                {
                    "message": {
                        "content": '{"instruction": "问题", "output": "回答"'  # 缺少结束括号
                    }
                }
            ]
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
    
    def test_handle_missing_choices_in_response(self, ai_analyzer, sample_topic):
        """测试处理缺少choices字段的响应"""
        mock_response = {
            "error": "No choices available"
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
    
    def test_handle_empty_choices_array(self, ai_analyzer, sample_topic):
        """测试处理空的choices数组"""
        mock_response = {
            "choices": []
        }
        
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.return_value = Mock(
                status_code=200,
                json=lambda: mock_response
            )
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []
    
    def test_handle_unexpected_exception(self, ai_analyzer, sample_topic):
        """测试处理意外异常"""
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_post.side_effect = Exception("Unexpected error")
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表，不抛出异常
            assert result == []
    
    def test_handle_json_decode_error_in_response(self, ai_analyzer, sample_topic):
        """测试处理响应JSON解析错误"""
        with patch.object(ai_analyzer.session, 'post') as mock_post:
            mock_response = Mock(status_code=200)
            mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
            mock_post.return_value = mock_response
            
            result = ai_analyzer.analyze_topic(sample_topic)
            
            # 验证返回空列表
            assert result == []


class TestAIProcessingFaultTolerance:
    """
    属性测试：AI处理容错性
    
    Feature: chat-dataset-generator, Property 11: AI处理容错性
    Validates: Requirements 4.6
    
    对于任何主题组，如果AI处理失败或超时，系统应该能够继续处理下一个主题组，
    不应该导致程序崩溃或终止。
    """
    
    @given(
        topics=st.lists(
            st.builds(
                TopicGroup,
                topic_id=st.text(min_size=5, max_size=30, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_-')),
                messages=st.lists(
                    st.builds(
                        Message,
                        local_id=st.integers(min_value=1, max_value=1000000),
                        create_time=st.integers(min_value=1704067200, max_value=1735689600),
                        formatted_time=st.just("2024-01-01 10:00:00"),
                        type=st.just("text"),
                        local_type=st.just(1),
                        content=st.text(min_size=1, max_size=100),
                        is_send=st.integers(min_value=0, max_value=1),
                        sender_display_name=st.text(min_size=1, max_size=20),
                    ),
                    min_size=3,
                    max_size=10
                ),
                start_time=st.integers(min_value=1704067200, max_value=1735689600),
                end_time=st.integers(min_value=1704067200, max_value=1735689600),
                message_count=st.integers(min_value=3, max_value=10),
                formatted_start_time=st.just("2024-01-01 10:00:00"),
                formatted_end_time=st.just("2024-01-01 10:10:00")
            ),
            min_size=1,
            max_size=5
        ),
        participant_id=st.text(min_size=5, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_'))
    )
    @settings(max_examples=20, deadline=None)
    def test_analyze_topic_never_crashes_on_failure(self, topics, participant_id):
        """
        属性测试：对于任何主题组列表，即使AI处理失败，
        analyze_topic方法也不应该抛出异常，而应该返回空列表
        """
        # 创建AI分析器实例，使用无效的endpoint确保请求失败
        ai_analyzer = AITopicAnalyzer(
            api_key="invalid_key",
            endpoint="https://test.api.com/v1/chat/completions",
            model="test-model",
            max_retries=1  # 减少重试次数以加快测试
        )
        ai_analyzer.session.post = Mock(side_effect=requests.exceptions.RequestException("network error"))
        
        # 对每个主题进行分析
        for topic in topics:
            try:
                result = ai_analyzer.analyze_topic(topic)
                
                # 验证：即使失败，也应该返回列表（可能为空）
                assert isinstance(result, list), "analyze_topic应该始终返回列表"
                
                # 验证：返回的列表中的元素应该是DialoguePair类型
                for pair in result:
                    assert isinstance(pair, DialoguePair), "返回列表中的元素应该是DialoguePair类型"
                
            except Exception as e:
                # 如果抛出异常，测试失败
                pytest.fail(f"analyze_topic不应该抛出异常，但抛出了: {type(e).__name__}: {str(e)}")
    
    @given(
        topics=st.lists(
            st.builds(
                TopicGroup,
                topic_id=st.text(min_size=5, max_size=30, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_-')),
                messages=st.lists(
                    st.builds(
                        Message,
                        local_id=st.integers(min_value=1, max_value=1000000),
                        create_time=st.integers(min_value=1704067200, max_value=1735689600),
                        formatted_time=st.just("2024-01-01 10:00:00"),
                        type=st.just("text"),
                        local_type=st.just(1),
                        content=st.text(min_size=1, max_size=100),
                        is_send=st.integers(min_value=0, max_value=1),
                        sender_display_name=st.text(min_size=1, max_size=20),
                    ),
                    min_size=3,
                    max_size=10
                ),
                start_time=st.integers(min_value=1704067200, max_value=1735689600),
                end_time=st.integers(min_value=1704067200, max_value=1735689600),
                message_count=st.integers(min_value=3, max_value=10),
                formatted_start_time=st.just("2024-01-01 10:00:00"),
                formatted_end_time=st.just("2024-01-01 10:10:00")
            ),
            min_size=2,
            max_size=5
        ),
        participant_id=st.text(min_size=5, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_'))
    )
    @settings(max_examples=20, deadline=None)
    def test_analyze_batch_continues_on_individual_failures(self, topics, participant_id):
        """
        属性测试：对于任何主题组列表，即使某些主题处理失败，
        analyze_batch应该继续处理其他主题，不应该崩溃
        """
        # 创建AI分析器实例，使用无效的endpoint确保请求失败
        ai_analyzer = AITopicAnalyzer(
            api_key="invalid_key",
            endpoint="https://test.api.com/v1/chat/completions",
            model="test-model",
            max_retries=1  # 减少重试次数以加快测试
        )
        ai_analyzer.session.post = Mock(side_effect=requests.exceptions.RequestException("network error"))
        
        try:
            # 批量分析主题
            result = ai_analyzer.analyze_batch(topics, max_workers=2)
            
            # 验证：即使所有主题都失败，也应该返回列表（可能为空）
            assert isinstance(result, list), "analyze_batch应该始终返回列表"
            
            # 验证：返回的列表中的元素应该是DialoguePair类型
            for pair in result:
                assert isinstance(pair, DialoguePair), "返回列表中的元素应该是DialoguePair类型"
            
        except Exception as e:
            # 如果抛出异常，测试失败
            pytest.fail(f"analyze_batch不应该抛出异常，但抛出了: {type(e).__name__}: {str(e)}")
    
    @given(
        topic=st.builds(
            TopicGroup,
            topic_id=st.text(min_size=5, max_size=30, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_-')),
            messages=st.lists(
                st.builds(
                    Message,
                    local_id=st.integers(min_value=1, max_value=1000000),
                    create_time=st.integers(min_value=1704067200, max_value=1735689600),
                    formatted_time=st.just("2024-01-01 10:00:00"),
                    type=st.just("text"),
                    local_type=st.just(1),
                    content=st.text(min_size=1, max_size=100),
                    is_send=st.integers(min_value=0, max_value=1),
                    sender_display_name=st.text(min_size=1, max_size=20),
                ),
                min_size=3,
                max_size=10
            ),
            start_time=st.integers(min_value=1704067200, max_value=1735689600),
            end_time=st.integers(min_value=1704067200, max_value=1735689600),
            message_count=st.integers(min_value=3, max_value=10),
            formatted_start_time=st.just("2024-01-01 10:00:00"),
            formatted_end_time=st.just("2024-01-01 10:10:00")
        ),
        participant_id=st.text(min_size=5, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_'))
    )
    @settings(max_examples=20, deadline=None)
    def test_timeout_handling_returns_empty_list(self, topic, participant_id):
        """
        属性测试：对于任何主题组，当请求超时时，
        analyze_topic应该返回空列表而不是抛出异常
        """
        ai_analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://test.api.com/v1/chat/completions",
            model="test-model",
            max_retries=1  # 减少重试次数
        )
        ai_analyzer.session.post = Mock(side_effect=requests.exceptions.Timeout("timeout"))
        
        try:
            result = ai_analyzer.analyze_topic(topic)
            
            # 验证：超时应该返回空列表
            assert isinstance(result, list), "超时时应该返回列表"
            # 由于超时，结果应该为空
            assert len(result) == 0, "超时时应该返回空列表"
            
        except Exception as e:
            # 如果抛出异常，测试失败
            pytest.fail(f"超时不应该抛出异常，但抛出了: {type(e).__name__}: {str(e)}")
    
    @given(
        topics=st.lists(
            st.builds(
                TopicGroup,
                topic_id=st.text(min_size=5, max_size=30, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_-')),
                messages=st.lists(
                    st.builds(
                        Message,
                        local_id=st.integers(min_value=1, max_value=1000000),
                        create_time=st.integers(min_value=1704067200, max_value=1735689600),
                        formatted_time=st.just("2024-01-01 10:00:00"),
                        type=st.just("text"),
                        local_type=st.just(1),
                        content=st.text(min_size=1, max_size=100),
                        is_send=st.integers(min_value=0, max_value=1),
                        sender_display_name=st.text(min_size=1, max_size=20),
                    ),
                    min_size=3,
                    max_size=10
                ),
                start_time=st.integers(min_value=1704067200, max_value=1735689600),
                end_time=st.integers(min_value=1704067200, max_value=1735689600),
                message_count=st.integers(min_value=3, max_value=10),
                formatted_start_time=st.just("2024-01-01 10:00:00"),
                formatted_end_time=st.just("2024-01-01 10:10:00")
            ),
            min_size=1,
            max_size=3
        ),
        participant_id=st.text(min_size=5, max_size=20, alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_'))
    )
    @settings(max_examples=20, deadline=None)
    def test_server_error_handling_returns_empty_list(self, topics, participant_id):
        """
        属性测试：对于任何主题组列表，当服务器返回错误（5xx）时，
        系统应该返回空列表而不是崩溃
        """
        ai_analyzer = AITopicAnalyzer(
            api_key="test_key",
            endpoint="https://test.api.com/v1/chat/completions",
            model="test-model",
            max_retries=1  # 减少重试次数
        )
        ai_analyzer.session.post = Mock(return_value=Mock(status_code=500, json=lambda: {"error": "server error"}))
        
        try:
            for topic in topics:
                result = ai_analyzer.analyze_topic(topic)
                
                # 验证：服务器错误应该返回空列表
                assert isinstance(result, list), "服务器错误时应该返回列表"
                assert len(result) == 0, "服务器错误时应该返回空列表"
            
        except Exception as e:
            # 如果抛出异常，测试失败
            pytest.fail(f"服务器错误不应该抛出异常，但抛出了: {type(e).__name__}: {str(e)}")

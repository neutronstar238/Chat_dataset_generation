"""
消息过滤器单元测试
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import re
import pytest
from hypothesis import given, strategies as st
from message_filter import MessageFilter
from data_models import Message


def create_test_message(
    local_type: int = 1,
    content: str = "测试消息",
    sender_display_name: str = "测试用户"
) -> Message:
    """创建测试消息对象"""
    return Message(
        local_id=1,
        create_time=1234567890,
        formatted_time="2024-01-01 12:00:00",
        type="text",
        local_type=local_type,
        content=content,
        is_send=1,
        sender_display_name=sender_display_name,
    )


class TestMessageFilter:
    """MessageFilter类的单元测试"""
    
    def test_valid_text_message(self):
        """测试有效的文本消息"""
        filter = MessageFilter()
        message = create_test_message(local_type=1, content="这是一条有效的文本消息")
        
        assert filter.is_valid_message(message) is True
    
    def test_invalid_image_message(self):
        """测试图片消息应该被过滤"""
        filter = MessageFilter()
        message = create_test_message(local_type=3, content="图片内容")
        
        assert filter.is_valid_message(message) is False
    
    def test_invalid_file_message(self):
        """测试文件消息应该被过滤"""
        filter = MessageFilter()
        message = create_test_message(local_type=25769803825, content="文件内容")
        
        assert filter.is_valid_message(message) is False
    
    def test_invalid_animation_emoji_message(self):
        """测试动画表情消息应该被过滤"""
        filter = MessageFilter()
        message = create_test_message(local_type=47, content="动画表情")
        
        assert filter.is_valid_message(message) is False
    
    def test_invalid_placeholder_image(self):
        """测试包含[图片]占位符的消息应该被过滤"""
        filter = MessageFilter()
        message = create_test_message(local_type=1, content="[图片]")
        
        assert filter.is_valid_message(message) is False
    
    def test_invalid_placeholder_video(self):
        """测试包含[视频]占位符的消息应该被过滤"""
        filter = MessageFilter()
        message = create_test_message(local_type=1, content="[视频]")
        
        assert filter.is_valid_message(message) is False
    
    def test_invalid_placeholder_file(self):
        """测试包含[文件]占位符的消息应该被过滤"""
        filter = MessageFilter()
        message = create_test_message(local_type=1, content="[文件]")
        
        assert filter.is_valid_message(message) is False
    
    def test_empty_content(self):
        """测试空内容消息应该被过滤"""
        filter = MessageFilter()
        message = create_test_message(local_type=1, content="")
        
        assert filter.is_valid_message(message) is False
    
    def test_whitespace_only_content(self):
        """测试仅包含空白字符的消息应该被过滤"""
        filter = MessageFilter()
        message = create_test_message(local_type=1, content="   \n\t  ")
        
        assert filter.is_valid_message(message) is False
    
    def test_message_too_short(self):
        """测试过短的消息应该被过滤"""
        filter = MessageFilter(min_message_length=5)
        message = create_test_message(local_type=1, content="短")
        
        assert filter.is_valid_message(message) is False
    
    def test_emoji_cleaning_enabled(self):
        """测试启用表情清理功能"""
        filter = MessageFilter(enable_emoji_cleaning=True)
        content = "你好[微笑]今天天气不错[太阳]"
        
        cleaned = filter.clean_content(content)
        assert "[微笑]" not in cleaned
        assert "[太阳]" not in cleaned
        assert "你好" in cleaned
        assert "今天天气不错" in cleaned
    
    def test_emoji_cleaning_disabled(self):
        """测试禁用表情清理功能（保留表情）"""
        filter = MessageFilter(enable_emoji_cleaning=False)
        content = "你好[微笑]今天天气不错[太阳]"
        
        cleaned = filter.clean_content(content)
        assert "[微笑]" in cleaned
        assert "[太阳]" in cleaned
    
    def test_filter_messages_list(self):
        """测试过滤消息列表"""
        filter = MessageFilter()
        messages = [
            create_test_message(local_type=1, content="有效消息1"),
            create_test_message(local_type=3, content="图片消息"),
            create_test_message(local_type=1, content="有效消息2"),
            create_test_message(local_type=1, content="[图片]"),
            create_test_message(local_type=1, content="有效消息3"),
            create_test_message(local_type=1, content=""),
        ]
        
        filtered = filter.filter_messages(messages)
        
        assert len(filtered) == 3
        assert filtered[0].content == "有效消息1"
        assert filtered[1].content == "有效消息2"
        assert filtered[2].content == "有效消息3"
    
    def test_clean_content_removes_extra_whitespace(self):
        """测试清理多余空白字符"""
        filter = MessageFilter()
        content = "这是   一条    有很多   空格的   消息"
        
        cleaned = filter.clean_content(content)
        assert cleaned == "这是 一条 有很多 空格的 消息"
    
    def test_message_with_emoji_in_content(self):
        """测试包含表情的消息（不是占位符）"""
        filter = MessageFilter(enable_emoji_cleaning=False)
        message = create_test_message(local_type=1, content="你好[微笑]")
        
        # 表情符号不是占位符，应该被保留
        assert filter.is_valid_message(message) is True


# ============================================================================
# Property-Based Tests
# ============================================================================

class TestMessageFilterProperties:
    """MessageFilter的属性测试（使用Hypothesis）"""
    
    @given(st.lists(
        st.builds(
            Message,
            local_id=st.integers(min_value=1, max_value=1000000),
            create_time=st.integers(min_value=1000000000, max_value=2000000000),
            formatted_time=st.text(min_size=1, max_size=50),
            type=st.text(min_size=1, max_size=20),
            local_type=st.sampled_from([
                1,  # 有效文本消息
                3,  # 图片
                47,  # 动画表情
                25769803825,  # 文件
                244813135921,  # 其他类型
                21474836529,  # 其他类型
                219043332145  # 其他类型
            ]),
            content=st.one_of(
                st.text(min_size=2, max_size=100),  # 正常文本
                st.just(""),  # 空内容
                st.just("   "),  # 仅空白
                st.just("[图片]"),  # 占位符
                st.just("[视频]"),
                st.just("[文件]"),
                st.just("[动画表情]"),
            ),
            is_send=st.integers(min_value=0, max_value=1),
            sender_display_name=st.text(min_size=1, max_size=50),
        ),
        min_size=0,
        max_size=50
    ))
    def test_property_message_type_filtering_correctness(self, messages):
        """
        Property 4: 消息类型过滤正确性
        
        对于任何消息列表，过滤后的消息数量应该小于或等于原始数量，
        且所有过滤后的消息的localType都应该等于1（文本消息）。
        
        **Validates: Requirements 2.1, 2.2, 2.3, 2.4**
        **Feature: chat-dataset-generator, Property 4: 消息类型过滤正确性**
        """
        filter = MessageFilter()
        
        # 执行过滤
        filtered_messages = filter.filter_messages(messages)
        
        # Property 1: 过滤后的消息数量应该小于或等于原始数量
        assert len(filtered_messages) <= len(messages), \
            f"过滤后的消息数量({len(filtered_messages)})不应该大于原始数量({len(messages)})"
        
        # Property 2: 所有过滤后的消息的localType都应该等于1（文本消息）
        for msg in filtered_messages:
            assert msg.local_type == MessageFilter.VALID_TEXT_TYPE, \
                f"过滤后的消息localType应该为{MessageFilter.VALID_TEXT_TYPE}，但实际为{msg.local_type}"
        
        # Property 3: 所有过滤后的消息不应该在无效类型列表中
        for msg in filtered_messages:
            assert msg.local_type not in MessageFilter.INVALID_TYPES, \
                f"过滤后的消息localType({msg.local_type})不应该在无效类型列表中"
        
        # Property 4: 所有过滤后的消息内容不应该包含无效占位符
        for msg in filtered_messages:
            for pattern in MessageFilter.INVALID_PATTERNS:
                assert pattern not in msg.content, \
                    f"过滤后的消息内容不应该包含占位符'{pattern}'，但消息内容为: {msg.content}"
        
        # Property 5: 所有过滤后的消息内容不应该为空或仅包含空白
        for msg in filtered_messages:
            assert msg.content and msg.content.strip(), \
                f"过滤后的消息内容不应该为空或仅包含空白，但消息内容为: '{msg.content}'"
    
    @given(st.lists(
        st.builds(
            Message,
            local_id=st.integers(min_value=1, max_value=1000000),
            create_time=st.integers(min_value=1000000000, max_value=2000000000),
            formatted_time=st.text(min_size=1, max_size=50),
            type=st.just("text"),
            local_type=st.just(1),  # 只测试文本类型消息
            content=st.one_of(
                st.text(min_size=2, max_size=100),  # 正常文本
                st.just("[图片]"),
                st.just("[视频]"),
                st.just("[文件]"),
                st.just("[动画表情]"),
                st.just("[语音]"),
                st.just("[位置]"),
                st.just("[链接]"),
                st.just("[红包]"),
                st.just("[转账]"),
                st.text(min_size=5, max_size=50).map(lambda t: f"前面的文字[图片]后面的文字"),
                st.text(min_size=5, max_size=50).map(lambda t: f"包含[视频]的消息"),
                st.text(min_size=5, max_size=50).map(lambda t: f"[文件]在开头"),
                st.text(min_size=5, max_size=50).map(lambda t: f"在结尾[动画表情]"),
            ),
            is_send=st.integers(min_value=0, max_value=1),
            sender_display_name=st.text(min_size=1, max_size=50),
        ),
        min_size=0,
        max_size=50
    ))
    def test_property_content_placeholder_filtering(self, messages):
        """
        Property 5: 内容占位符过滤
        
        对于任何消息列表，过滤后不应该包含内容为"[图片]"、"[视频]"、"[文件]"等占位符的消息。
        
        **Validates: Requirements 2.5**
        **Feature: chat-dataset-generator, Property 5: 内容占位符过滤**
        """
        filter = MessageFilter()
        
        # 执行过滤
        filtered_messages = filter.filter_messages(messages)
        
        # Property 1: 过滤后的消息不应该包含任何无效占位符
        for msg in filtered_messages:
            for pattern in MessageFilter.INVALID_PATTERNS:
                assert pattern not in msg.content, \
                    f"过滤后的消息内容不应该包含占位符'{pattern}'，但消息内容为: '{msg.content}'"
        
        # Property 2: 统计验证 - 包含占位符的消息应该被过滤掉
        # 计算原始消息中包含占位符的数量
        original_with_placeholders = sum(
            1 for msg in messages 
            if any(pattern in msg.content for pattern in MessageFilter.INVALID_PATTERNS)
        )
        
        # 计算过滤后消息中包含占位符的数量（应该为0）
        filtered_with_placeholders = sum(
            1 for msg in filtered_messages 
            if any(pattern in msg.content for pattern in MessageFilter.INVALID_PATTERNS)
        )
        
        assert filtered_with_placeholders == 0, \
            f"过滤后不应该有包含占位符的消息，但发现了{filtered_with_placeholders}条"
    
    @given(st.lists(
        st.builds(
            Message,
            local_id=st.integers(min_value=1, max_value=1000000),
            create_time=st.integers(min_value=1000000000, max_value=2000000000),
            formatted_time=st.text(min_size=1, max_size=50),
            type=st.just("text"),
            local_type=st.just(1),  # 只测试文本类型消息
            content=st.one_of(
                st.text(min_size=2, max_size=100),  # 正常文本
                st.just(""),  # 空字符串
                st.just(" "),  # 单个空格
                st.just("  "),  # 多个空格
                st.just("\n"),  # 换行符
                st.just("\t"),  # 制表符
                st.just("\r"),  # 回车符
                st.just("   \n\t  "),  # 混合空白字符
                st.just("\n\n\n"),  # 多个换行
                st.just("\t\t\t"),  # 多个制表符
                st.text(alphabet=st.characters(whitelist_categories=('Zs', 'Zl', 'Zp')), min_size=1, max_size=20),  # 各种Unicode空白字符
            ),
            is_send=st.integers(min_value=0, max_value=1),
            sender_display_name=st.text(min_size=1, max_size=50),
        ),
        min_size=0,
        max_size=50
    ))
    def test_property_empty_content_filtering(self, messages):
        """
        Property 6: 空内容过滤
        
        对于任何消息列表，过滤后不应该包含内容为空或仅包含空白字符的消息。
        
        **Validates: Requirements 2.6**
        **Feature: chat-dataset-generator, Property 6: 空内容过滤**
        """
        filter = MessageFilter()
        
        # 执行过滤
        filtered_messages = filter.filter_messages(messages)
        
        # Property 1: 过滤后的消息内容不应该为空
        for msg in filtered_messages:
            assert msg.content, \
                f"过滤后的消息内容不应该为空字符串，但消息ID {msg.local_id} 的内容为空"
        
        # Property 2: 过滤后的消息内容去除空白后不应该为空
        for msg in filtered_messages:
            assert msg.content.strip(), \
                f"过滤后的消息内容去除空白后不应该为空，但消息ID {msg.local_id} 的内容为: '{msg.content}'"
        
        # Property 3: 统计验证 - 空内容或仅空白的消息应该被过滤掉
        # 计算原始消息中空内容或仅空白的数量
        original_empty_count = sum(
            1 for msg in messages 
            if not msg.content or not msg.content.strip()
        )
        
        # 计算过滤后消息中空内容或仅空白的数量（应该为0）
        filtered_empty_count = sum(
            1 for msg in filtered_messages 
            if not msg.content or not msg.content.strip()
        )
        
        assert filtered_empty_count == 0, \
            f"过滤后不应该有空内容或仅空白的消息，但发现了{filtered_empty_count}条"
        
        # Property 4: 过滤后的消息数量应该等于原始消息数量减去空内容消息数量（以及其他无效消息）
        assert len(filtered_messages) <= len(messages) - original_empty_count, \
            f"过滤后的消息数量({len(filtered_messages)})应该小于或等于原始数量({len(messages)})减去空内容数量({original_empty_count})"
    
    @given(
        st.lists(
            st.builds(
                Message,
                local_id=st.integers(min_value=1, max_value=1000000),
                create_time=st.integers(min_value=1000000000, max_value=2000000000),
                formatted_time=st.text(min_size=1, max_size=20),
                type=st.just("text"),
                local_type=st.just(1),  # 只测试文本类型消息
                content=st.one_of(
                    # 包含各种表情符号的消息
                    st.just("你好[微笑]"),
                    st.just("[OK]很好"),
                    st.just("今天天气不错[太阳]真的很好"),
                    st.just("哈哈[大笑]真有意思[鼓掌]"),
                    st.just("[爱心]喜欢你[玫瑰]"),
                    # 不包含表情的普通消息
                    st.text(min_size=5, max_size=30, alphabet=st.characters(
                        blacklist_characters='[]',
                        blacklist_categories=('Cc', 'Cs')
                    )),
                ),
                is_send=st.integers(min_value=0, max_value=1),
                sender_display_name=st.text(min_size=1, max_size=20),
            ),
            min_size=1,
            max_size=20
        ),
        st.booleans()  # enable_emoji_cleaning 配置
    )
    def test_property_emoji_handling_consistency(self, messages, enable_emoji_cleaning):
        """
        Property 7: 表情符号处理一致性
        
        对于任何包含表情符号（如[OK]、[吃瓜]）的消息，根据配置设置，
        要么所有表情都被清理，要么所有表情都被保留。
        
        **Validates: Requirements 2.7**
        **Feature: chat-dataset-generator, Property 7: 表情符号处理一致性**
        """
        filter = MessageFilter(enable_emoji_cleaning=enable_emoji_cleaning)
        
        # 执行过滤
        filtered_messages = filter.filter_messages(messages)
        
        # 定义表情符号模式（聊天平台表情格式：[中文或英文]）
        emoji_pattern = re.compile(r'\[[\u4e00-\u9fa5a-zA-Z]+\]')
        
        # Property 1: 如果启用表情清理，所有过滤后的消息都不应该包含表情符号
        if enable_emoji_cleaning:
            for msg in filtered_messages:
                emojis_found = emoji_pattern.findall(msg.content)
                # 排除无效占位符（它们应该已经被过滤掉了）
                valid_emojis = [e for e in emojis_found if e not in MessageFilter.INVALID_PATTERNS]
                
                assert len(valid_emojis) == 0, \
                    f"启用表情清理时，消息内容不应该包含表情符号，但发现: {valid_emojis}，消息内容: '{msg.content}'"
        
        # Property 2: 如果禁用表情清理，检查表情是否被保留
        # 通过统计验证而不是逐个匹配，避免索引匹配问题
        if not enable_emoji_cleaning:
            # 统计原始有效消息中的所有表情符号
            original_valid_emojis = []
            for msg in messages:
                if filter.is_valid_message(msg):
                    emojis = emoji_pattern.findall(msg.content)
                    valid_emojis = [e for e in emojis if e not in MessageFilter.INVALID_PATTERNS]
                    original_valid_emojis.extend(valid_emojis)
            
            # 统计过滤后消息中的所有表情符号
            filtered_valid_emojis = []
            for msg in filtered_messages:
                emojis = emoji_pattern.findall(msg.content)
                valid_emojis = [e for e in emojis if e not in MessageFilter.INVALID_PATTERNS]
                filtered_valid_emojis.extend(valid_emojis)
            
            # 表情符号应该被保留（数量和内容应该一致）
            assert sorted(original_valid_emojis) == sorted(filtered_valid_emojis), \
                f"禁用表情清理时，表情符号应该被保留。原始: {sorted(original_valid_emojis)}，过滤后: {sorted(filtered_valid_emojis)}"
        
        # Property 3: 一致性检查 - 同一配置下，所有消息的表情处理方式应该一致
        for msg in filtered_messages:
            emojis_in_msg = emoji_pattern.findall(msg.content)
            valid_emojis_in_msg = [e for e in emojis_in_msg if e not in MessageFilter.INVALID_PATTERNS]
            
            if enable_emoji_cleaning:
                # 启用清理时，不应该有任何表情
                assert len(valid_emojis_in_msg) == 0, \
                    f"配置为清理表情时，所有消息都不应该包含表情，但消息包含: {valid_emojis_in_msg}"
            # 如果禁用清理，表情可以存在（已在Property 2中验证）
        
        # Property 4: 表情清理不应该影响非表情内容的总量
        # 通过比较去除表情后的总字符数来验证
        if enable_emoji_cleaning:
            # 计算原始有效消息去除表情后的总内容
            original_text_parts = []
            for msg in messages:
                if filter.is_valid_message(msg):
                    text_without_emoji = emoji_pattern.sub('', msg.content)
                    cleaned_text = ' '.join(text_without_emoji.split())
                    if cleaned_text:  # 只添加非空内容
                        original_text_parts.append(cleaned_text)
            
            # 计算过滤后消息去除表情后的总内容
            filtered_text_parts = []
            for msg in filtered_messages:
                text_without_emoji = emoji_pattern.sub('', msg.content)
                cleaned_text = ' '.join(text_without_emoji.split())
                if cleaned_text:  # 只添加非空内容
                    filtered_text_parts.append(cleaned_text)
            
            # 非表情内容应该保持一致
            assert sorted(original_text_parts) == sorted(filtered_text_parts), \
                f"表情清理不应该改变非表情内容。原始: {sorted(original_text_parts)}，过滤后: {sorted(filtered_text_parts)}"

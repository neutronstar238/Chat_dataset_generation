"""
主题分组器测试
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
from hypothesis import given, strategies as st, assume
from topic_grouper import TopicGrouper
from data_models import Message, TopicGroup


def create_test_message(
    create_time: int,
    content: str = "测试消息",
    local_id: int = 1
) -> Message:
    """创建测试消息对象"""
    return Message(
        local_id=local_id,
        create_time=create_time,
        formatted_time="2024-01-01 12:00:00",
        type="text",
        local_type=1,
        content=content,
        is_send=1,
        sender_display_name="测试用户",
    )


class TestTopicGrouper:
    """TopicGrouper类的单元测试"""
    
    def test_empty_messages(self):
        """测试空消息列表"""
        grouper = TopicGrouper()
        groups = grouper.group_by_time([])
        
        assert len(groups) == 0
    
    def test_single_message(self):
        """测试单条消息（少于最小消息数）"""
        grouper = TopicGrouper(min_messages=3)
        messages = [create_test_message(create_time=1000000000)]
        
        groups = grouper.group_by_time(messages)
        
        # 单条消息少于最小消息数，应该被过滤
        assert len(groups) == 0
    
    def test_messages_within_threshold(self):
        """测试时间间隔在阈值内的消息应该在同一主题组"""
        grouper = TopicGrouper(time_gap_threshold=2, min_messages=3)
        
        # 创建3条消息，时间间隔都在2小时内
        base_time = 1000000000
        messages = [
            create_test_message(create_time=base_time, local_id=1),
            create_test_message(create_time=base_time + 3600, local_id=2),  # +1小时
            create_test_message(create_time=base_time + 5400, local_id=3),  # +1.5小时
        ]
        
        groups = grouper.group_by_time(messages)
        
        assert len(groups) == 1
        assert groups[0].message_count == 3
    
    def test_messages_exceed_threshold(self):
        """测试时间间隔超过阈值的消息应该分到不同主题组"""
        grouper = TopicGrouper(time_gap_threshold=2, min_messages=2)
        
        # 创建两组消息，中间间隔超过2小时
        base_time = 1000000000
        messages = [
            create_test_message(create_time=base_time, local_id=1),
            create_test_message(create_time=base_time + 3600, local_id=2),  # +1小时
            create_test_message(create_time=base_time + 10801, local_id=3),  # +3小时+1秒（超过阈值）
            create_test_message(create_time=base_time + 14401, local_id=4),  # +4小时+1秒
        ]
        
        groups = grouper.group_by_time(messages)
        
        assert len(groups) == 2
        assert groups[0].message_count == 2
        assert groups[1].message_count == 2
    
    def test_filter_small_groups(self):
        """测试过滤消息数量过少的主题组"""
        grouper = TopicGrouper(time_gap_threshold=2, min_messages=3)
        
        # 创建多个主题组，有些消息数少于最小值
        base_time = 1000000000
        messages = [
            # 第一组：2条消息（少于最小值）
            create_test_message(create_time=base_time, local_id=1),
            create_test_message(create_time=base_time + 1800, local_id=2),
            # 第二组：3条消息（满足最小值）
            create_test_message(create_time=base_time + 10801, local_id=3),  # +3小时+1秒
            create_test_message(create_time=base_time + 12601, local_id=4),
            create_test_message(create_time=base_time + 14401, local_id=5),
            # 第三组：1条消息（少于最小值）
            create_test_message(create_time=base_time + 21602, local_id=6),  # +6小时+2秒
        ]
        
        groups = grouper.group_by_time(messages)
        
        # 只有第二组满足最小消息数要求
        assert len(groups) == 1
        assert groups[0].message_count == 3
    
    def test_topic_id_generation(self):
        """测试主题ID生成"""
        grouper = TopicGrouper(min_messages=2)
        
        base_time = 1000000000
        messages = [
            create_test_message(create_time=base_time, local_id=1),
            create_test_message(create_time=base_time + 1800, local_id=2),
        ]
        
        groups = grouper.group_by_time(messages)
        
        assert len(groups) == 1
        assert groups[0].topic_id.startswith("topic_")
        assert len(groups[0].topic_id) > len("topic_")
    
    def test_unsorted_messages(self):
        """测试未排序的消息列表应该被自动排序"""
        grouper = TopicGrouper(min_messages=3)
        
        base_time = 1000000000
        # 创建乱序的消息列表
        messages = [
            create_test_message(create_time=base_time + 5400, local_id=3),
            create_test_message(create_time=base_time, local_id=1),
            create_test_message(create_time=base_time + 3600, local_id=2),
        ]
        
        groups = grouper.group_by_time(messages)
        
        assert len(groups) == 1
        # 验证消息已按时间排序
        assert groups[0].messages[0].local_id == 1
        assert groups[0].messages[1].local_id == 2
        assert groups[0].messages[2].local_id == 3
    
    def test_topic_group_time_range(self):
        """测试主题组的时间范围"""
        grouper = TopicGrouper(min_messages=2)
        
        base_time = 1000000000
        messages = [
            create_test_message(create_time=base_time, local_id=1),
            create_test_message(create_time=base_time + 3600, local_id=2),
        ]
        
        groups = grouper.group_by_time(messages)
        
        assert len(groups) == 1
        assert groups[0].start_time == base_time
        assert groups[0].end_time == base_time + 3600
    
    def test_is_new_topic_method(self):
        """测试is_new_topic方法"""
        grouper = TopicGrouper(time_gap_threshold=2)
        
        base_time = 1000000000
        msg1 = create_test_message(create_time=base_time)
        msg2_within = create_test_message(create_time=base_time + 3600)  # +1小时
        msg2_exceed = create_test_message(create_time=base_time + 10800)  # +3小时
        
        # 时间间隔在阈值内，不应该创建新主题
        assert grouper.is_new_topic(msg1, msg2_within) is False
        
        # 时间间隔超过阈值，应该创建新主题
        assert grouper.is_new_topic(msg1, msg2_exceed) is True


# ============================================================================
# Property-Based Tests
# ============================================================================

class TestTopicGrouperProperties:
    """TopicGrouper的属性测试（使用Hypothesis）"""
    
    @given(
        st.lists(
            st.integers(min_value=1000000000, max_value=2000000000),
            min_size=2,
            max_size=50
        ),
        st.integers(min_value=1, max_value=10)  # time_gap_threshold in hours
    )
    def test_property_time_interval_correctness(self, timestamps, time_gap_threshold):
        """
        Property 7: 主题分组时间间隔正确性
        
        对于任何消息列表，如果两条相邻消息的时间间隔超过配置的阈值，
        它们应该被分到不同的主题组。
        
        **Validates: Requirements 3.2**
        **Feature: chat-dataset-generator, Property 7: 主题分组时间间隔正确性**
        """
        # 创建消息列表
        messages = [
            create_test_message(create_time=ts, local_id=i)
            for i, ts in enumerate(timestamps, start=1)
        ]
        
        # 使用min_messages=1以便测试所有分组（不过滤小组）
        grouper = TopicGrouper(time_gap_threshold=time_gap_threshold, min_messages=1)
        
        # 执行分组
        groups = grouper.group_by_time(messages)
        
        # Property 1: 每个主题组内的相邻消息时间间隔不应该超过阈值
        time_gap_seconds = time_gap_threshold * 3600
        
        for group in groups:
            for i in range(len(group.messages) - 1):
                time_diff = group.messages[i + 1].create_time - group.messages[i].create_time
                assert time_diff <= time_gap_seconds, \
                    f"主题组内相邻消息的时间间隔({time_diff}秒)不应该超过阈值({time_gap_seconds}秒)"
        
        # Property 2: 不同主题组之间的边界消息时间间隔应该超过阈值
        for i in range(len(groups) - 1):
            last_msg_of_current = groups[i].messages[-1]
            first_msg_of_next = groups[i + 1].messages[0]
            time_diff = first_msg_of_next.create_time - last_msg_of_current.create_time
            
            assert time_diff > time_gap_seconds, \
                f"不同主题组边界消息的时间间隔({time_diff}秒)应该超过阈值({time_gap_seconds}秒)"
        
        # Property 3: 所有消息都应该被分配到某个主题组
        total_messages_in_groups = sum(group.message_count for group in groups)
        assert total_messages_in_groups == len(messages), \
            f"所有消息都应该被分配到主题组，但原始消息数({len(messages)})与分组后消息数({total_messages_in_groups})不一致"
        
        # Property 4: 主题组应该按时间顺序排列
        for i in range(len(groups) - 1):
            assert groups[i].end_time <= groups[i + 1].start_time, \
                f"主题组应该按时间顺序排列，但组{i}的结束时间({groups[i].end_time})晚于组{i+1}的开始时间({groups[i+1].start_time})"
    
    @given(
        st.lists(
            st.integers(min_value=1000000000, max_value=2000000000),
            min_size=1,
            max_size=50
        ),
        st.integers(min_value=1, max_value=20)  # min_messages
    )
    def test_property_message_count_filtering(self, timestamps, min_messages):
        """
        Property 8: 主题组消息数量过滤
        
        对于任何主题组列表，过滤后不应该包含消息数量少于配置最小值的主题组。
        
        **Validates: Requirements 3.5**
        **Feature: chat-dataset-generator, Property 8: 主题组消息数量过滤**
        """
        # 创建消息列表
        messages = [
            create_test_message(create_time=ts, local_id=i)
            for i, ts in enumerate(timestamps, start=1)
        ]
        
        grouper = TopicGrouper(time_gap_threshold=2, min_messages=min_messages)
        
        # 执行分组
        groups = grouper.group_by_time(messages)
        
        # Property 1: 所有主题组的消息数量都应该大于或等于最小值
        for group in groups:
            assert group.message_count >= min_messages, \
                f"主题组的消息数量({group.message_count})应该大于或等于最小值({min_messages})"
        
        # Property 2: 验证过滤逻辑 - 先不过滤，然后手动过滤，结果应该一致
        # 使用min_messages=1获取所有分组
        grouper_no_filter = TopicGrouper(time_gap_threshold=2, min_messages=1)
        all_groups = grouper_no_filter.group_by_time(messages)
        
        # 手动过滤
        manually_filtered = [g for g in all_groups if g.message_count >= min_messages]
        
        # 结果应该一致
        assert len(groups) == len(manually_filtered), \
            f"过滤后的主题组数量({len(groups)})应该等于手动过滤的数量({len(manually_filtered)})"
        
        # Property 3: 过滤后的主题组数量应该小于或等于未过滤的数量
        assert len(groups) <= len(all_groups), \
            f"过滤后的主题组数量({len(groups)})不应该大于未过滤的数量({len(all_groups)})"
        
        # Property 4: 如果所有主题组的消息数都少于最小值，结果应该为空
        if all(g.message_count < min_messages for g in all_groups):
            assert len(groups) == 0, \
                f"当所有主题组消息数都少于最小值时，过滤后应该为空，但实际有{len(groups)}个主题组"
    
    @given(
        st.lists(
            st.integers(min_value=1000000000, max_value=2000000000),
            min_size=2,
            max_size=50
        )
    )
    def test_property_time_order_preservation(self, timestamps):
        """
        Property 9: 主题组时间顺序保持
        
        对于任何主题组，组内消息的时间戳应该保持单调递增（或非递减）。
        
        **Validates: Requirements 3.7**
        **Feature: chat-dataset-generator, Property 9: 主题组时间顺序保持**
        """
        # 创建消息列表（可能是乱序的）
        messages = [
            create_test_message(create_time=ts, local_id=i)
            for i, ts in enumerate(timestamps, start=1)
        ]
        
        grouper = TopicGrouper(time_gap_threshold=2, min_messages=1)
        
        # 执行分组
        groups = grouper.group_by_time(messages)
        
        # Property 1: 每个主题组内的消息时间戳应该单调递增（或非递减）
        for group in groups:
            for i in range(len(group.messages) - 1):
                current_time = group.messages[i].create_time
                next_time = group.messages[i + 1].create_time
                
                assert current_time <= next_time, \
                    f"主题组内消息时间戳应该单调递增，但消息{i}的时间({current_time})晚于消息{i+1}的时间({next_time})"
        
        # Property 2: 主题组的start_time应该等于第一条消息的时间
        for group in groups:
            assert group.start_time == group.messages[0].create_time, \
                f"主题组的start_time({group.start_time})应该等于第一条消息的时间({group.messages[0].create_time})"
        
        # Property 3: 主题组的end_time应该等于最后一条消息的时间
        for group in groups:
            assert group.end_time == group.messages[-1].create_time, \
                f"主题组的end_time({group.end_time})应该等于最后一条消息的时间({group.messages[-1].create_time})"
        
        # Property 4: 主题组的start_time应该小于或等于end_time
        for group in groups:
            assert group.start_time <= group.end_time, \
                f"主题组的start_time({group.start_time})应该小于或等于end_time({group.end_time})"
        
        # Property 5: 验证所有消息都保持了原始的时间顺序关系
        # 收集所有分组后的消息
        all_grouped_messages = []
        for group in groups:
            all_grouped_messages.extend(group.messages)
        
        # 按时间排序原始消息
        sorted_original = sorted(messages, key=lambda m: m.create_time)
        
        # 分组后的消息顺序应该与排序后的原始消息顺序一致
        assert len(all_grouped_messages) == len(sorted_original), \
            f"分组后的消息总数({len(all_grouped_messages)})应该等于原始消息数({len(sorted_original)})"
        
        for i, (grouped_msg, original_msg) in enumerate(zip(all_grouped_messages, sorted_original)):
            assert grouped_msg.create_time == original_msg.create_time, \
                f"分组后消息{i}的时间({grouped_msg.create_time})应该等于原始排序后消息的时间({original_msg.create_time})"
            assert grouped_msg.local_id == original_msg.local_id, \
                f"分组后消息{i}的ID({grouped_msg.local_id})应该等于原始排序后消息的ID({original_msg.local_id})"

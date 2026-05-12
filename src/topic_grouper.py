"""
主题分组器模块

本模块负责按时间间隔将消息分组成对话主题。
通过分析消息之间的时间间隔，将相关的对话归为同一主题组，
为后续的AI主题分析提供完整的对话上下文。
"""

from datetime import datetime
from typing import List
from src.data_models import Message, TopicGroup


class TopicGrouper:
    """
    主题分组器类
    
    按时间间隔将消息分组成对话主题，过滤掉消息数量过少的主题组。
    每个主题组包含一段时间内连续的对话消息。
    """
    
    def __init__(self, time_gap_threshold: int = 2, min_messages: int = 3):
        """
        初始化主题分组器
        
        Args:
            time_gap_threshold: 主题分组时间间隔阈值（小时），默认2小时
            min_messages: 每个主题组的最小消息数量，默认3条
        """
        self.time_gap_threshold = time_gap_threshold
        self.min_messages = min_messages
        # 将小时转换为秒
        self.time_gap_seconds = time_gap_threshold * 3600
    
    def group_by_time(self, messages: List[Message]) -> List[TopicGroup]:
        """
        按时间间隔分组消息
        
        Args:
            messages: 消息列表（应该已经按时间排序）
        
        Returns:
            主题组列表
        """
        if not messages:
            return []
        
        # 确保消息按时间排序
        sorted_messages = sorted(messages, key=lambda m: m.create_time)
        
        # 开始分组
        all_groups = []
        current_group_messages = [sorted_messages[0]]
        
        for i in range(1, len(sorted_messages)):
            prev_message = sorted_messages[i - 1]
            current_message = sorted_messages[i]
            
            # 判断是否应该创建新主题
            if self.is_new_topic(prev_message, current_message):
                # 创建当前主题组
                topic_group = self.create_topic_group(current_group_messages)
                all_groups.append(topic_group)
                
                # 开始新主题组
                current_group_messages = [current_message]
            else:
                # 继续当前主题组
                current_group_messages.append(current_message)
        
        # 处理最后一个主题组
        if current_group_messages:
            topic_group = self.create_topic_group(current_group_messages)
            all_groups.append(topic_group)
        
        # 过滤掉消息数量过少的主题组
        filtered_groups = self.filter_small_groups(all_groups)
        
        return filtered_groups
    
    def is_new_topic(self, msg1: Message, msg2: Message) -> bool:
        """
        判断两条消息是否应该分到不同主题
        
        Args:
            msg1: 前一条消息
            msg2: 后一条消息
        
        Returns:
            如果应该创建新主题返回True，否则返回False
        """
        # 计算时间间隔（秒）
        time_gap = msg2.create_time - msg1.create_time
        
        # 如果时间间隔超过阈值，创建新主题
        return time_gap > self.time_gap_seconds
    
    def create_topic_group(self, messages: List[Message]) -> TopicGroup:
        """
        创建主题组对象
        
        Args:
            messages: 属于该主题的消息列表
        
        Returns:
            TopicGroup对象
        """
        if not messages:
            raise ValueError("消息列表不能为空")
        
        # 获取开始和结束时间
        start_time = messages[0].create_time
        end_time = messages[-1].create_time
        
        # 生成唯一的主题ID
        # 格式: topic_YYYYMMDD_NNN
        start_datetime = datetime.fromtimestamp(start_time)
        date_str = start_datetime.strftime("%Y%m%d")
        time_str = start_datetime.strftime("%H%M%S")
        topic_id = f"topic_{date_str}_{time_str}"
        
        # 格式化时间字符串
        formatted_start = start_datetime.strftime("%Y-%m-%d %H:%M:%S")
        end_datetime = datetime.fromtimestamp(end_time)
        formatted_end = end_datetime.strftime("%Y-%m-%d %H:%M:%S")
        
        return TopicGroup(
            topic_id=topic_id,
            messages=messages,
            start_time=start_time,
            end_time=end_time,
            message_count=len(messages),
            formatted_start_time=formatted_start,
            formatted_end_time=formatted_end
        )
    
    def filter_small_groups(self, groups: List[TopicGroup]) -> List[TopicGroup]:
        """
        过滤掉消息数量过少的主题组
        
        Args:
            groups: 原始主题组列表
        
        Returns:
            过滤后的主题组列表
        """
        return [
            group for group in groups 
            if group.message_count >= self.min_messages
        ]

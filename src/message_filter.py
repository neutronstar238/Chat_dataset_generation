"""
消息过滤器模块

本模块负责过滤和清洗聊天消息，移除无效消息（图片、文件、表情等非文本内容），
只保留有效的文本消息用于后续的对话对提取和AI处理。
"""

import re
from typing import Optional
from src.data_models import Message


class MessageFilter:
    """
    消息过滤器类
    
    负责过滤无效消息，清洗消息内容，确保只保留高质量的文本消息。
    支持过滤多种类型的非文本消息和占位符内容。
    """
    
    # 有效的文本消息类型
    VALID_TEXT_TYPE = 1
    
    # 无效的消息类型列表
    # 3: 图片, 47: 动画表情, 25769803825: 文件
    # 244813135921: 其他类型, 21474836529: 其他类型, 219043332145: 其他类型
    INVALID_TYPES = [3, 47, 25769803825, 244813135921, 21474836529, 219043332145]
    
    # 无效内容占位符模式
    INVALID_PATTERNS = [
        "[图片]",
        "[视频]",
        "[文件]",
        "[动画表情]",
        "[语音]",
        "[位置]",
        "[链接]",
        "[红包]",
        "[转账]"
    ]
    
    # 常见聊天表情占位符模式（如：[表情名称]）
    EMOJI_PATTERN = re.compile(r'\[[\u4e00-\u9fa5a-zA-Z]+\]')
    
    def __init__(self, enable_emoji_cleaning: bool = False, min_message_length: int = 2):
        """
        初始化消息过滤器
        
        Args:
            enable_emoji_cleaning: 是否清理表情符号，默认False（保留表情）
            min_message_length: 最小消息长度，默认2个字符
        """
        self.enable_emoji_cleaning = enable_emoji_cleaning
        self.min_message_length = min_message_length
    
    def is_valid_message(self, message: Message) -> bool:
        """
        判断消息是否有效
        
        Args:
            message: 待判断的消息对象
        
        Returns:
            bool: 消息有效返回True，否则返回False
        """
        # 检查消息类型
        if message.local_type != self.VALID_TEXT_TYPE:
            return False
        
        # 检查消息类型是否在无效列表中
        if message.local_type in self.INVALID_TYPES:
            return False
        
        # 检查内容是否为空或仅包含空白字符
        if not message.content or not message.content.strip():
            return False
        
        # 检查内容是否包含无效占位符
        for pattern in self.INVALID_PATTERNS:
            if pattern in message.content:
                return False
        
        # 清理后检查长度
        cleaned_content = self.clean_content(message.content)
        if len(cleaned_content.strip()) < self.min_message_length:
            return False
        
        return True
    
    def filter_messages(self, messages: list[Message]) -> list[Message]:
        """
        过滤消息列表，返回有效消息
        
        Args:
            messages: 原始消息列表
        
        Returns:
            list[Message]: 过滤后的有效消息列表
        """
        valid_messages = []
        
        for message in messages:
            if self.is_valid_message(message):
                # 创建新的消息对象，内容已清理
                cleaned_message = Message(
                    local_id=message.local_id,
                    create_time=message.create_time,
                    formatted_time=message.formatted_time,
                    type=message.type,
                    local_type=message.local_type,
                    content=self.clean_content(message.content),
                    is_send=message.is_send,
                    sender_display_name=message.sender_display_name,
                )
                valid_messages.append(cleaned_message)
        
        return valid_messages
    
    def clean_content(self, content: str) -> str:
        """
        清理消息内容
        
        Args:
            content: 原始消息内容
        
        Returns:
            str: 清理后的消息内容
        """
        if not content:
            return ""
        
        cleaned = content
        
        # 如果启用表情清理，移除所有表情符号
        if self.enable_emoji_cleaning:
            cleaned = self.EMOJI_PATTERN.sub('', cleaned)
        
        # 移除多余的空白字符
        cleaned = ' '.join(cleaned.split())
        
        return cleaned.strip()

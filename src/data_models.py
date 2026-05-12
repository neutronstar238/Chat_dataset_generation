"""
数据模型定义

本模块定义了系统中使用的所有数据模型，使用dataclass实现。
包括聊天记录、消息、主题组、对话对和训练条目等核心数据结构。
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Message:
    """消息"""
    local_id: int
    create_time: int
    formatted_time: str
    type: str
    local_type: int
    content: str
    is_send: int          # 1=我发送，0=对方发送
    sender_display_name: str


@dataclass
class ChatRecord:
    """聊天记录"""
    messages: list[Message]


@dataclass
class TopicGroup:
    """对话主题组"""
    topic_id: str
    messages: list[Message]
    start_time: int
    end_time: int
    message_count: int
    formatted_start_time: str
    formatted_end_time: str


@dataclass
class DialogueMetadata:
    """对话元数据"""
    topic_id: str
    timestamp: int
    formatted_time: str
    source: str  # "topic_analysis" or "dialogue_extraction"
    # 以下字段用于向后兼容和测试，在新架构中可选
    instruction_sender: Optional[str] = None
    output_sender: Optional[str] = None
    session_id: Optional[str] = None


@dataclass
class DialoguePair:
    """对话对"""
    instruction: str
    output: str
    input: str = ""
    metadata: Optional[DialogueMetadata] = None


@dataclass
class TrainingEntry:
    """训练数据条目（Qwen3:14b格式）"""
    instruction: str
    input: str
    output: str

"""文件加载器模块。

本模块负责扫描目录、加载和解析JSON格式的聊天记录文件。输入可以来自任意聊天
导出工具，加载后只保留消息内容、时间和匿名发送方方向，不保留账号、昵称等个人
身份字段。
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Any
from src.data_models import ChatRecord, Message
from src.privacy import PrivacySanitizer


class FileLoader:
    """
    文件加载器类
    
    负责扫描指定目录下的所有JSON文件，加载并解析为ChatRecord对象。
    提供容错机制，跳过无效文件而不影响其他文件的处理。
    """
    
    def __init__(self, data_dir: str):
        """
        初始化文件加载器
        
        Args:
            data_dir: 聊天记录文件所在目录路径
        """
        self.data_dir = data_dir
    
    def scan_files(self) -> list[str]:
        """
        扫描目录下所有.json文件
        
        Returns:
            包含所有.json文件完整路径的列表
        
        Raises:
            FileNotFoundError: 如果指定目录不存在
        """
        data_path = Path(self.data_dir)
        
        if not data_path.exists():
            raise FileNotFoundError(f"目录不存在: {self.data_dir}")
        
        if not data_path.is_dir():
            raise NotADirectoryError(f"路径不是目录: {self.data_dir}")
        
        json_files = []
        for file_path in data_path.glob("*.json"):
            if file_path.is_file():
                json_files.append(str(file_path))
        
        return json_files
    
    def load_file(self, file_path: str) -> Optional[ChatRecord]:
        """
        加载并解析单个JSON文件
        
        支持格式：
        - 标准格式：顶层为 {"messages": [...]}
        - 带会话信息格式：顶层为 {"session": {...}, "messages": [...]}
        - 直接数组格式：顶层为 [...]
        
        每条消息须包含 content。发送方可由 isSend/is_send/role/sender 等字段推断；
        解析结果只保留 is_send=1/0 和匿名 sender_display_name。
        
        Args:
            file_path: JSON文件的完整路径
        
        Returns:
            解析成功返回ChatRecord对象，失败返回None
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            sanitizer = PrivacySanitizer.from_chat_payload(data)

            # 兼容多种顶层结构
            if isinstance(data, list):
                messages_data = data
            elif isinstance(data, dict):
                if 'messages' not in data:
                    print(f"文件格式错误，缺少 messages 字段: {file_path}")
                    return None
                messages_data = data['messages']
            else:
                print(f"未知文件格式: {file_path}")
                return None
            
            # 解析消息列表
            messages = []
            for msg_data in messages_data:
                if not isinstance(msg_data, dict):
                    continue
                try:
                    is_send = self._parse_is_send(msg_data)
                    create_time = self._normalize_timestamp(
                        msg_data.get('createTime', msg_data.get('timestamp', msg_data.get('time', 0)))
                    )
                    formatted_time = msg_data.get('formattedTime') or msg_data.get('formatted_time')
                    if not formatted_time and create_time:
                        formatted_time = datetime.fromtimestamp(create_time).strftime("%Y-%m-%d %H:%M:%S")

                    message = Message(
                        local_id=self._parse_int(msg_data.get('localId', msg_data.get('id', 0)), 0),
                        create_time=create_time,
                        formatted_time=formatted_time or '',
                        type=str(msg_data.get('type', msg_data.get('messageType', 'text'))),
                        local_type=self._parse_local_type(msg_data),
                        content=sanitizer.sanitize_text(msg_data.get('content', msg_data.get('text', ''))),
                        is_send=is_send,
                        sender_display_name=sanitizer.anonymize_sender(is_send),
                    )
                    messages.append(message)
                except Exception as e:
                    print(f"消息解析错误，跳过: {e}")
                    continue
            
            return ChatRecord(messages=messages)
            
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {file_path} - {e}")
            return None
        except FileNotFoundError:
            print(f"文件不存在: {file_path}")
            return None
        except PermissionError:
            print(f"权限不足，无法读取文件: {file_path}")
            return None
        except Exception as e:
            print(f"加载文件时发生未知错误: {file_path} - {e}")
            return None
    
    def load_all(self) -> list[ChatRecord]:
        """
        批量加载所有聊天记录文件
        
        Returns:
            成功加载的ChatRecord对象列表
        """
        json_files = self.scan_files()
        chat_records = []
        
        print(f"找到 {len(json_files)} 个JSON文件")
        
        for file_path in json_files:
            print(f"正在加载: {os.path.basename(file_path)}")
            chat_record = self.load_file(file_path)
            
            if chat_record is not None:
                chat_records.append(chat_record)
                print(f"成功加载，包含 {len(chat_record.messages)} 条消息")
            else:
                print(f"加载失败，跳过该文件")
        
        print(f"\n总计成功加载 {len(chat_records)} 个聊天记录文件")
        return chat_records

    def _parse_local_type(self, msg_data: dict[str, Any]) -> int:
        value = msg_data.get('localType')
        if value is None:
            value = msg_data.get('local_type')
        if value is not None:
            return self._parse_int(value, 0)

        message_type = str(msg_data.get('type', msg_data.get('messageType', 'text'))).lower()
        if message_type in {'text', 'txt', 'message'}:
            return 1
        return 0

    def _parse_is_send(self, msg_data: dict[str, Any]) -> int:
        for key in ('isSend', 'is_send', 'fromMe', 'from_me', 'mine'):
            if key in msg_data:
                return 1 if self._parse_bool(msg_data.get(key)) else 0

        role = str(
            msg_data.get('role', msg_data.get('senderRole', msg_data.get('sender', '')))
        ).strip().lower()
        if role in {'me', 'self', 'mine', 'assistant', 'bot', '我', '自己'}:
            return 1
        return 0

    def _normalize_timestamp(self, value: Any) -> int:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return 0
            if stripped.isdigit():
                value = int(stripped)
            else:
                for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                    try:
                        return int(datetime.strptime(stripped[:19], fmt).timestamp())
                    except ValueError:
                        continue
                return 0

        timestamp = self._parse_int(value, 0)
        if timestamp > 10_000_000_000:
            timestamp //= 1000
        return timestamp

    def _parse_bool(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in {'1', 'true', 'yes', 'y', 'me', 'self', '我'}
        return False

    def _parse_int(self, value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

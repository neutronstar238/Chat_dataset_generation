"""配置管理器模块"""
import os
from typing import Optional
from dotenv import load_dotenv


class ConfigManager:
    """配置管理器，负责从.env文件加载和验证配置"""
    
    def __init__(self, env_file: str = ".env"):
        """
        初始化配置管理器
        
        Args:
            env_file: .env文件路径，默认为".env"
        """
        self.env_file = env_file
        
        # 必需配置项
        self.data_dir: Optional[str] = None
        self.output_file: Optional[str] = None
        self.ai_api_key: Optional[str] = None
        self.ai_api_endpoint: Optional[str] = None
        self.ai_model: Optional[str] = None
        
        # 可选配置项（带默认值）
        self.time_gap_threshold: int = 2  # 主题分组时间间隔（小时）
        self.min_messages_per_topic: int = 3  # 每个主题最小消息数
        self.max_retries: int = 3
        self.concurrent_requests: int = 5
        self.enable_emoji_cleaning: bool = False
        self.enable_deduplication: bool = True
        self.enable_desensitization: bool = True
        self.min_message_length: int = 2
    
    def load_from_env(self) -> None:
        """从.env文件加载配置"""
        load_dotenv(self.env_file, override=True)
        
        # 加载必需配置项
        self.data_dir = os.getenv('DATA_DIR')
        self.output_file = os.getenv('OUTPUT_FILE')
        self.ai_api_key = os.getenv('AI_API_KEY')
        self.ai_api_endpoint = os.getenv('AI_API_ENDPOINT')
        self.ai_model = os.getenv('AI_MODEL')
        
        # 加载数值型配置项
        try:
            self.time_gap_threshold = int(os.getenv('TIME_GAP_THRESHOLD', '2'))
        except ValueError:
            self.time_gap_threshold = 2
        
        try:
            self.min_messages_per_topic = int(os.getenv('MIN_MESSAGES_PER_TOPIC', '3'))
        except ValueError:
            self.min_messages_per_topic = 3
        
        try:
            self.max_retries = int(os.getenv('MAX_RETRIES', '3'))
        except ValueError:
            self.max_retries = 3
        
        try:
            self.concurrent_requests = int(os.getenv('CONCURRENT_REQUESTS', '5'))
        except ValueError:
            self.concurrent_requests = 5
        
        try:
            self.min_message_length = int(os.getenv('MIN_MESSAGE_LENGTH', '2'))
        except ValueError:
            self.min_message_length = 2
        
        # 加载布尔型配置项
        self.enable_emoji_cleaning = os.getenv('ENABLE_EMOJI_CLEANING', 'false').lower() == 'true'
        self.enable_deduplication = os.getenv('ENABLE_DEDUPLICATION', 'true').lower() == 'true'
        self.enable_desensitization = os.getenv('ENABLE_DESENSITIZATION', 'true').lower() == 'true'
    
    def validate(self) -> bool:
        """
        验证必需配置项是否完整
        
        Returns:
            bool: 如果所有必需配置项都存在且非空，返回True；否则返回False
        """
        required_fields = {
            'DATA_DIR': self.data_dir,
            'OUTPUT_FILE': self.output_file,
            'AI_API_KEY': self.ai_api_key,
            'AI_API_ENDPOINT': self.ai_api_endpoint,
            'AI_MODEL': self.ai_model
        }
        
        missing_fields = []
        for field_name, field_value in required_fields.items():
            if not field_value or (isinstance(field_value, str) and not field_value.strip()):
                missing_fields.append(field_name)
        
        if missing_fields:
            print(f"❌ 配置验证失败：以下必需配置项缺失或为空：{', '.join(missing_fields)}")
            return False
        
        return True
    
    def get_summary(self) -> dict:
        """
        返回配置摘要（隐藏敏感信息）
        
        Returns:
            dict: 配置摘要字典
        """
        return {
            'data_dir': self.data_dir,
            'output_file': self.output_file,
            'ai_api_key': '***' + (self.ai_api_key[-4:] if self.ai_api_key and len(self.ai_api_key) > 4 else '****'),
            'ai_api_endpoint': self.ai_api_endpoint,
            'ai_model': self.ai_model,
            'time_gap_threshold': self.time_gap_threshold,
            'min_messages_per_topic': self.min_messages_per_topic,
            'max_retries': self.max_retries,
            'concurrent_requests': self.concurrent_requests,
            'enable_emoji_cleaning': self.enable_emoji_cleaning,
            'enable_deduplication': self.enable_deduplication,
            'enable_desensitization': self.enable_desensitization,
            'min_message_length': self.min_message_length
        }

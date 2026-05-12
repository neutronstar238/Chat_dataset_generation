"""
AI主题分析器模块

本模块负责调用AI API对整个主题的完整对话进行分析和提炼，
从一个完整的对话主题中提取多条高质量的训练数据。
这样可以保持对话的上下文连贯性，避免"前言不搭后语"的问题。
"""

import json
import time
from typing import List, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

from src.data_models import TopicGroup, DialoguePair, DialogueMetadata, Message
from src.privacy import PrivacySanitizer


class AITopicAnalyzer:
    """
    AI主题分析器类
    
    负责调用AI API分析整个主题并提炼多条训练数据。
    支持单个主题分析和批量并发分析，包含重试机制和错误处理。
    通过消息的 is_send 字段（1=我，0=对方）区分对话双方。
    """
    
    def __init__(self, api_key: str, endpoint: str, model: str, max_retries: int = 3):
        """
        初始化AI主题分析器
        
        Args:
            api_key: AI服务的API密钥
            endpoint: AI服务的API端点（base URL，如 https://api.deepseek.com）
            model: 使用的AI模型名称
            max_retries: 最大重试次数，默认为3
        """
        self.api_key = api_key
        # 如果endpoint不包含/chat/completions，自动添加
        if not endpoint.endswith('/chat/completions'):
            endpoint = endpoint.rstrip('/')
            if '/v1' not in endpoint:
                endpoint = f"{endpoint}/v1/chat/completions"
            else:
                endpoint = f"{endpoint}/chat/completions"
        self.endpoint = endpoint
        self.model = model
        self.max_retries = max_retries
        self.privacy_sanitizer = PrivacySanitizer()
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json'
        })
    
    def build_analysis_prompt(self, topic: TopicGroup) -> str:
        """
        构建AI分析提示词
        
        使用 is_send 字段区分发送方：is_send=1 为"我"，is_send=0 为"对方"。
        
        Args:
            topic: 主题组对象
            
        Returns:
            str: 构建好的提示词
        """
        formatted_messages = []
        for msg in topic.messages:
            sender = self.privacy_sanitizer.anonymize_sender(msg.is_send)
            content = self.privacy_sanitizer.sanitize_text(msg.content)
            formatted_messages.append(f"[{msg.formatted_time}] {sender}: {content}")
        
        messages_text = "\n".join(formatted_messages)
        
        prompt = f"""你是一个对话数据提炼专家。我会给你一段完整的聊天记录，请你从中提炼出多条适合用于AI模型微调的问答对。

聊天记录：
{messages_text}

提炼要求：
1. 识别这段对话的主题（如"讨论去图书馆"、"聊周末计划"等）
2. 从完整对话中提炼出多个有价值的问答对
3. 每个问答对应该：
   - 保持对话的自然风格和语气
   - 具有独立的训练价值
   - 上下文连贯、逻辑清晰
   - 问题（instruction）和回答（output）都不为空
4. 可以从不同角度提炼：
   - 直接的问答对
   - 隐含的知识点
   - 对话风格和习惯
   - 情感表达方式
5. 隐私和平台中立要求：
   - 不要输出真实姓名、昵称、账号ID、手机号、邮箱、身份证号、地址或链接
   - 不要出现具体聊天平台名称，统一写成普通聊天记录语境
   - 如果原文包含敏感信息，使用[姓名]、[手机号]、[邮箱]、[地址]、[链接]等占位符

请以JSON数组格式返回提炼结果：
[
  {{
    "instruction": "问题或指令",
    "output": "回答或响应"
  }},
  {{
    "instruction": "另一个问题",
    "output": "另一个回答"
  }}
]"""
        return prompt
    
    def parse_analysis_response(self, response: str) -> List[dict]:
        """
        解析AI返回的多条训练数据
        
        Args:
            response: AI返回的文本
            
        Returns:
            List[dict]: 解析后的字典列表，每个字典包含instruction和output字段；
                       如果解析失败返回空列表
        """
        try:
            data = json.loads(response)
            
            if not isinstance(data, list):
                return []
            
            valid_pairs = []
            for item in data:
                if isinstance(item, dict) and 'instruction' in item and 'output' in item:
                    if item['instruction'] and item['output']:
                        valid_pairs.append(item)
            
            return valid_pairs
            
        except json.JSONDecodeError:
            try:
                start_idx = response.find('[')
                end_idx = response.rfind(']')
                
                if start_idx != -1 and end_idx != -1:
                    json_str = response[start_idx:end_idx + 1]
                    data = json.loads(json_str)
                    
                    if isinstance(data, list):
                        valid_pairs = []
                        for item in data:
                            if isinstance(item, dict) and 'instruction' in item and 'output' in item:
                                if item['instruction'] and item['output']:
                                    valid_pairs.append(item)
                        return valid_pairs
            except (json.JSONDecodeError, ValueError):
                pass
            
            return []
    
    def analyze_topic(self, topic: TopicGroup) -> List[DialoguePair]:
        """
        分析单个主题并提炼多条训练数据
        
        Args:
            topic: 主题组对象
            
        Returns:
            List[DialoguePair]: 提炼出的对话对列表（如果处理失败，返回空列表）
        """
        prompt = self.build_analysis_prompt(topic)
        
        for attempt in range(self.max_retries):
            try:
                request_body = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": 0.7
                }
                
                response = self.session.post(
                    self.endpoint,
                    json=request_body,
                    timeout=60
                )
                
                if response.status_code == 200:
                    response_data = response.json()
                    
                    if 'choices' in response_data and len(response_data['choices']) > 0:
                        content = response_data['choices'][0].get('message', {}).get('content', '')
                        
                        parsed_pairs = self.parse_analysis_response(content)
                        
                        if parsed_pairs:
                            dialogue_pairs = []
                            for pair_data in parsed_pairs:
                                instruction = self.privacy_sanitizer.sanitize_text(pair_data['instruction'])
                                output = self.privacy_sanitizer.sanitize_text(pair_data['output'])
                                if not instruction or not output:
                                    continue

                                metadata = DialogueMetadata(
                                    topic_id=topic.topic_id,
                                    timestamp=topic.start_time,
                                    formatted_time=topic.formatted_start_time,
                                    source="topic_analysis"
                                )
                                
                                dialogue_pair = DialoguePair(
                                    instruction=instruction,
                                    output=output,
                                    input="",
                                    metadata=metadata
                                )
                                dialogue_pairs.append(dialogue_pair)
                            
                            return dialogue_pairs
                
                elif response.status_code == 429:
                    if attempt < self.max_retries - 1:
                        time.sleep(5 * (attempt + 1))
                    continue
                elif response.status_code >= 500:
                    if attempt < self.max_retries - 1:
                        time.sleep(2 * (attempt + 1))
                    continue
                
                if attempt < self.max_retries - 1:
                    time.sleep(1 * (attempt + 1))
                    
            except requests.exceptions.Timeout:
                if attempt < self.max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                continue
            except requests.exceptions.RequestException:
                if attempt < self.max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                continue
            except Exception:
                break
        
        return []
    
    def analyze_batch(
        self, 
        topics: List[TopicGroup], 
        max_workers: int = 5, 
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[DialoguePair]:
        """
        批量分析主题（支持并发）
        
        Args:
            topics: 主题组列表
            max_workers: 最大并发工作线程数，默认为5
            progress_callback: 进度回调函数，接收 (completed, total) 参数
            
        Returns:
            List[DialoguePair]: 所有提炼出的对话对列表
        """
        if not topics:
            return []
        
        all_pairs = []
        total = len(topics)
        completed = 0
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_topic = {
                executor.submit(self.analyze_topic, topic): topic 
                for topic in topics
            }
            
            for future in as_completed(future_to_topic):
                try:
                    pairs = future.result()
                    all_pairs.extend(pairs)
                except Exception:
                    pass
                
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)
        
        return all_pairs

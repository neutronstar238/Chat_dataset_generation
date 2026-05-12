"""
AI处理器模块

本模块负责调用AI API对对话对进行智能处理和优化。
支持单个处理和批量并发处理，包含重试机制和错误处理。
"""

import json
import time
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

from src.data_models import DialoguePair
from src.privacy import PrivacySanitizer


class AIProcessor:
    """AI处理器，负责调用AI API优化对话对质量"""
    
    def __init__(self, api_key: str, endpoint: str, model: str, max_retries: int = 3):
        """
        初始化AI处理器
        
        Args:
            api_key: AI服务的API密钥
            endpoint: AI服务的API端点
            model: 使用的AI模型名称
            max_retries: 最大重试次数，默认为3
        """
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model
        self.max_retries = max_retries
        self.privacy_sanitizer = PrivacySanitizer()
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json'
        })
    
    def build_prompt(self, pair: DialoguePair) -> str:
        """
        构建AI处理提示词
        
        Args:
            pair: 对话对
            
        Returns:
            str: 构建好的提示词
        """
        instruction = self.privacy_sanitizer.sanitize_text(pair.instruction)
        output = self.privacy_sanitizer.sanitize_text(pair.output)

        prompt = f"""你是一个对话数据清洗专家。请优化以下对话对，使其更适合用于AI模型微调：

原始对话：
问：{instruction}
答：{output}

优化要求：
1. 保持对话的原意和风格
2. 修正明显的错别字和语法错误
3. 移除无意义的语气词（如"嗯嗯"、"哈哈"等，但保留有意义的）
4. 确保对话连贯性
5. 如果对话过短或不完整，可以适当补充上下文
6. 不要输出真实姓名、昵称、账号ID、手机号、邮箱、身份证号、地址、链接或具体聊天平台名称

请以JSON格式返回优化后的对话：
{{
  "instruction": "优化后的问题",
  "output": "优化后的回答"
}}"""
        return prompt
    
    def parse_response(self, response_text: str) -> Optional[dict]:
        """
        解析AI返回结果
        
        Args:
            response_text: AI返回的文本
            
        Returns:
            dict: 解析后的字典，包含instruction和output字段；如果解析失败返回None
        """
        try:
            # 尝试直接解析JSON
            data = json.loads(response_text)
            
            # 确保data是字典类型
            if not isinstance(data, dict):
                return None
            
            # 验证必需字段
            if 'instruction' in data and 'output' in data:
                # 确保字段不为空
                if data['instruction'] and data['output']:
                    return data
            
            return None
        except json.JSONDecodeError:
            # 尝试从文本中提取JSON
            try:
                # 查找JSON代码块
                start_idx = response_text.find('{')
                end_idx = response_text.rfind('}')
                
                if start_idx != -1 and end_idx != -1:
                    json_str = response_text[start_idx:end_idx + 1]
                    data = json.loads(json_str)
                    
                    if 'instruction' in data and 'output' in data:
                        if data['instruction'] and data['output']:
                            return data
            except (json.JSONDecodeError, ValueError):
                pass
            
            return None
    
    def process_pair(self, pair: DialoguePair) -> DialoguePair:
        """
        处理单个对话对
        
        Args:
            pair: 待处理的对话对
            
        Returns:
            DialoguePair: 处理后的对话对（如果处理失败，返回原始对话对）
        """
        prompt = self.build_prompt(pair)
        
        for attempt in range(self.max_retries):
            try:
                # 构建请求体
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
                
                # 发送请求（增加超时时间到60秒）
                response = self.session.post(
                    self.endpoint,
                    json=request_body,
                    timeout=60
                )
                
                # 检查响应状态
                if response.status_code == 200:
                    response_data = response.json()
                    
                    # 提取AI返回的内容
                    if 'choices' in response_data and len(response_data['choices']) > 0:
                        content = response_data['choices'][0].get('message', {}).get('content', '')
                        
                        # 解析返回内容
                        parsed = self.parse_response(content)
                        
                        if parsed:
                            # 创建新的对话对
                            return DialoguePair(
                                instruction=self.privacy_sanitizer.sanitize_text(parsed['instruction']),
                                input=self.privacy_sanitizer.sanitize_text(pair.input),
                                output=self.privacy_sanitizer.sanitize_text(parsed['output']),
                                metadata=pair.metadata
                            )
                elif response.status_code == 429:
                    # API 限流，等待更长时间
                    if attempt < self.max_retries - 1:
                        time.sleep(5 * (attempt + 1))
                    continue
                elif response.status_code >= 500:
                    # 服务器错误，重试
                    if attempt < self.max_retries - 1:
                        time.sleep(2 * (attempt + 1))
                    continue
                
                # 如果不是最后一次尝试，等待后重试
                if attempt < self.max_retries - 1:
                    time.sleep(1 * (attempt + 1))  # 指数退避
                    
            except requests.exceptions.Timeout:
                # 超时，重试
                if attempt < self.max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                continue
            except requests.exceptions.RequestException as e:
                # 网络错误，重试
                if attempt < self.max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                continue
            except Exception:
                # 其他异常，直接返回原始对话对
                break
        
        # 所有重试都失败，返回原始对话对
        return pair
    
    def process_batch(self, pairs: list[DialoguePair], max_workers: int = 5, progress_callback=None) -> list[DialoguePair]:
        """
        批量处理对话对（支持并发）
        
        Args:
            pairs: 待处理的对话对列表
            max_workers: 最大并发工作线程数，默认为5
            progress_callback: 进度回调函数，接收 (completed, total) 参数
            
        Returns:
            list[DialoguePair]: 处理后的对话对列表
        """
        if not pairs:
            return []
        
        results = []
        total = len(pairs)
        completed = 0
        
        # 使用线程池并发处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_pair = {
                executor.submit(self.process_pair, pair): pair 
                for pair in pairs
            }
            
            # 收集结果
            for future in as_completed(future_to_pair):
                try:
                    result = future.result()
                    results.append(result)
                except Exception:
                    # 如果处理失败，使用原始对话对
                    original_pair = future_to_pair[future]
                    results.append(original_pair)
                
                # 更新进度
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)
        
        return results

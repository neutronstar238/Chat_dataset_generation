"""
数据集生成器模块

本模块负责将对话对转换为Qwen3:14b微调格式并保存到文件。
直接输出训练数据列表，不添加元数据包装。
"""

import json
import os
from typing import Optional
from src.data_models import DialoguePair
from src.privacy import PrivacySanitizer


class DatasetGenerator:
    """
    数据集生成器类
    
    将对话对转换为Qwen3:14b模型微调格式，并保存为JSON文件。
    输出格式为纯数据数组，不包含任何元数据或个人信息。
    """
    
    def __init__(self, output_file: str):
        """
        初始化数据集生成器
        
        Args:
            output_file: 输出文件路径
        """
        self.output_file = output_file
        self.privacy_sanitizer = PrivacySanitizer()
    
    def generate(self, pairs: list[DialoguePair], metadata: Optional[dict] = None) -> None:
        """
        生成并保存数据集（直接保存为训练数据列表，忽略元数据）
        
        Args:
            pairs: 对话对列表
            metadata: 忽略，保留参数仅用于接口兼容
        """
        formatted_data = self.format_for_qwen(pairs)
        self.save(formatted_data)
    
    def format_for_qwen(self, pairs: list[DialoguePair]) -> list[dict]:
        """
        转换为Qwen3:14b格式
        
        输出格式：
        [
          {"instruction": "...", "input": "", "output": "..."},
          ...
        ]
        
        Args:
            pairs: 对话对列表
        
        Returns:
            list[dict]: Qwen3:14b格式的训练数据列表
        """
        formatted_data = []
        
        for pair in pairs:
            instruction = self.privacy_sanitizer.sanitize_text(pair.instruction)
            input_text = self.privacy_sanitizer.sanitize_text(pair.input)
            output = self.privacy_sanitizer.sanitize_text(pair.output)

            if not instruction or not output:
                continue

            entry = {
                "instruction": instruction,
                "input": input_text,
                "output": output
            }
            formatted_data.append(entry)
        
        return formatted_data
    
    def save(self, dataset: list[dict]) -> None:
        """
        保存训练数据列表到JSON文件
        
        Args:
            dataset: 训练数据列表
        
        Raises:
            IOError: 文件写入失败时抛出
        """
        try:
            output_dir = os.path.dirname(self.output_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
            
            file_exists = os.path.exists(self.output_file)
            
            with open(self.output_file, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)
            
            if file_exists:
                print(f"数据集已保存（覆盖原文件）: {self.output_file}")
            else:
                print(f"数据集已保存: {self.output_file}")
            
            print(f"总条目数: {len(dataset)}")
            
        except IOError as e:
            print(f"无法保存文件: {e}")
            raise
        except Exception as e:
            print(f"保存文件时发生错误: {e}")
            raise

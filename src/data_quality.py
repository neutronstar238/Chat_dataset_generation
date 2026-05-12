"""
数据质量增强模块

本模块负责对对话对进行质量过滤和增强，包括：
1. 短对话过滤
2. 对话去重
3. 敏感信息脱敏（可选）
4. 多轮对话合并（可选）
"""

from src.data_models import DialoguePair
from src.privacy import PrivacySanitizer


class DataQualityEnhancer:
    """数据质量增强器，负责过滤和增强对话对质量"""
    
    def __init__(
        self,
        min_length: int = 2,
        enable_deduplication: bool = True,
        enable_desensitization: bool = False,
        enable_multi_turn_merge: bool = False
    ):
        """
        初始化数据质量增强器
        
        Args:
            min_length: 最小对话长度，默认为2个字符
            enable_deduplication: 是否启用去重，默认为True
            enable_desensitization: 是否启用脱敏，默认为False
            enable_multi_turn_merge: 是否启用多轮对话合并，默认为False
        """
        self.min_length = min_length
        self.enable_deduplication = enable_deduplication
        self.enable_desensitization = enable_desensitization
        self.enable_multi_turn_merge = enable_multi_turn_merge
        self.privacy_sanitizer = PrivacySanitizer()
    
    def filter_short_dialogues(self, pairs: list[DialoguePair]) -> list[DialoguePair]:
        """
        过滤掉过短的对话对
        
        Args:
            pairs: 对话对列表
            
        Returns:
            list[DialoguePair]: 过滤后的对话对列表
        """
        filtered = []
        for pair in pairs:
            # 检查instruction和output的长度
            if len(pair.instruction) >= self.min_length and len(pair.output) >= self.min_length:
                filtered.append(pair)
        
        return filtered
    
    def deduplicate_dialogues(self, pairs: list[DialoguePair]) -> list[DialoguePair]:
        """
        对话去重，移除instruction和output都完全相同的对话对
        
        Args:
            pairs: 对话对列表
            
        Returns:
            list[DialoguePair]: 去重后的对话对列表
        """
        seen = set()
        deduplicated = []
        
        for pair in pairs:
            # 使用instruction和output的组合作为唯一标识
            key = (pair.instruction, pair.output)
            
            if key not in seen:
                seen.add(key)
                deduplicated.append(pair)
        
        return deduplicated
    
    def desensitize_content(self, content: str) -> str:
        """
        对内容进行脱敏处理
        
        Args:
            content: 原始内容
            
        Returns:
            str: 脱敏后的内容
        """
        if not self.enable_desensitization:
            return content
        
        return self.privacy_sanitizer.sanitize_text(content)
    
    def desensitize_dialogues(self, pairs: list[DialoguePair]) -> list[DialoguePair]:
        """
        对对话对进行脱敏处理
        
        Args:
            pairs: 对话对列表
            
        Returns:
            list[DialoguePair]: 脱敏后的对话对列表
        """
        if not self.enable_desensitization:
            return pairs
        
        desensitized = []
        for pair in pairs:
            desensitized_pair = DialoguePair(
                instruction=self.desensitize_content(pair.instruction),
                input=self.desensitize_content(pair.input),
                output=self.desensitize_content(pair.output),
                metadata=pair.metadata
            )
            desensitized.append(desensitized_pair)
        
        return desensitized
    
    def merge_multi_turn_dialogues(self, pairs: list[DialoguePair]) -> list[DialoguePair]:
        """
        合并多轮连续对话
        
        注意：这是一个简化实现，实际应用中可能需要更复杂的逻辑
        来判断哪些对话应该合并
        
        Args:
            pairs: 对话对列表
            
        Returns:
            list[DialoguePair]: 合并后的对话对列表
        """
        if not self.enable_multi_turn_merge or not pairs:
            return pairs
        
        merged = []
        i = 0
        
        while i < len(pairs):
            current_pair = pairs[i]
            
            # 检查是否有连续的对话可以合并
            # 简化逻辑：如果下一个对话的时间戳在5分钟内，且发送者相同，则合并
            if i + 1 < len(pairs):
                next_pair = pairs[i + 1]
                time_diff = next_pair.metadata.timestamp - current_pair.metadata.timestamp
                
                # 如果时间差小于5分钟（300秒），且instruction发送者相同
                if (time_diff < 300 and 
                    current_pair.metadata.instruction_sender == next_pair.metadata.instruction_sender):
                    # 合并对话
                    merged_instruction = current_pair.instruction + "\n" + next_pair.instruction
                    merged_output = current_pair.output + "\n" + next_pair.output
                    
                    merged_pair = DialoguePair(
                        instruction=merged_instruction,
                        input=current_pair.input,
                        output=merged_output,
                        metadata=current_pair.metadata
                    )
                    merged.append(merged_pair)
                    i += 2  # 跳过下一个对话
                    continue
            
            # 如果不能合并，直接添加当前对话
            merged.append(current_pair)
            i += 1
        
        return merged
    
    def enhance(self, pairs: list[DialoguePair]) -> list[DialoguePair]:
        """
        对对话对列表进行完整的质量增强处理
        
        处理顺序：
        1. 过滤短对话
        2. 去重
        3. 脱敏
        4. 多轮对话合并
        
        Args:
            pairs: 原始对话对列表
            
        Returns:
            list[DialoguePair]: 增强后的对话对列表
        """
        # 1. 过滤短对话
        result = self.filter_short_dialogues(pairs)
        
        # 2. 去重
        if self.enable_deduplication:
            result = self.deduplicate_dialogues(result)
        
        # 3. 脱敏
        if self.enable_desensitization:
            result = self.desensitize_dialogues(result)
        
        # 4. 多轮对话合并
        if self.enable_multi_turn_merge:
            result = self.merge_multi_turn_dialogues(result)
        
        return result

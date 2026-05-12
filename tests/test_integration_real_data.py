"""
真实数据端到端集成测试

使用项目中的真实聊天记录文件进行测试，验证系统能够正确处理实际数据。
"""

import pytest
import os
import json
import tempfile
from unittest.mock import patch
from src.config_manager import ConfigManager
from src.dataset_pipeline import DatasetPipeline


def create_mock_ai_analyze_batch():
    """创建通用的 AI 分析 mock 函数"""
    def mock_ai_analyze_batch(topics, max_workers=1, progress_callback=None):
        """模拟AI分析主题并提炼对话对"""
        from src.data_models import DialoguePair, DialogueMetadata
        pairs = []
        
        for topic in topics:
            messages = topic.messages
            for i in range(len(messages) - 1):
                msg1 = messages[i]
                msg2 = messages[i + 1]
                
                # 通过 is_send 区分发送方
                if msg1.is_send != msg2.is_send:
                    if msg1.is_send == 1:
                        instruction = msg2.content
                        output = msg1.content
                    else:
                        instruction = msg1.content
                        output = msg2.content
                    
                    metadata = DialogueMetadata(
                        topic_id=topic.topic_id,
                        timestamp=msg2.create_time,
                        formatted_time=msg2.formatted_time,
                        source="topic_analysis"
                    )
                    
                    pair = DialoguePair(
                        instruction=instruction,
                        input="",
                        output=output,
                        metadata=metadata
                    )
                    pairs.append(pair)
        
        return pairs
    
    return mock_ai_analyze_batch


class TestRealDataIntegration:
    """使用真实聊天记录数据的集成测试"""
    
    @pytest.fixture
    def real_data_dir(self):
        """获取真实聊天记录目录"""
        data_dir = "Char_log"
        if not os.path.exists(data_dir):
            pytest.skip("真实聊天记录目录不存在，跳过测试")
        if not any(name.endswith(".json") for name in os.listdir(data_dir)):
            pytest.skip("真实聊天记录目录中没有JSON文件，跳过测试")
        return data_dir
    
    @pytest.fixture
    def config(self, real_data_dir):
        """创建使用真实数据的配置"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = ConfigManager()
            config.data_dir = real_data_dir
            config.output_file = os.path.join(tmpdir, "real_data_output.json")
            config.ai_api_key = "test_api_key"
            config.ai_api_endpoint = "https://test.api.com"
            config.ai_model = "test-model"
            config.max_retries = 1
            config.concurrent_requests = 1
            config.enable_emoji_cleaning = False
            config.enable_deduplication = True
            config.min_message_length = 2
            yield config
    
    @patch('src.ai_topic_analyzer.AITopicAnalyzer.analyze_batch')
    def test_real_data_processing(self, mock_ai_analyze, config, real_data_dir):
        """
        测试使用真实聊天记录数据的完整流程
        
        验证点：
        1. 能够加载真实的JSON文件
        2. 能够处理真实的消息格式
        3. 能够提取真实的对话对
        4. 生成的数据集格式正确
        """
        mock_ai_analyze.side_effect = create_mock_ai_analyze_batch()
        
        pipeline = DatasetPipeline(config)
        pipeline.run()
        
        assert pipeline.stats['total_files'] >= 1, "应该至少找到1个文件"
        assert pipeline.stats['loaded_files'] >= 1, "应该至少成功加载1个文件"
        assert pipeline.stats['total_messages'] > 0, "应该有消息"
        assert pipeline.stats['valid_messages'] > 0, "应该有有效消息"
        
        assert os.path.exists(config.output_file), "输出文件应该存在"
        
        with open(config.output_file, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        assert isinstance(dataset, list), "数据集应该是列表"
        assert len(dataset) > 0, "应该有训练数据"
        
        for entry in dataset:
            assert 'instruction' in entry
            assert 'input' in entry
            assert 'output' in entry
            assert entry['input'] == ""
            assert len(entry['instruction']) >= 2
            assert len(entry['output']) >= 2
        
        print(f"\n✅ 成功处理真实数据:")
        print(f"   - 文件数: {pipeline.stats['loaded_files']}")
        print(f"   - 总消息数: {pipeline.stats['total_messages']}")
        print(f"   - 有效消息数: {pipeline.stats['valid_messages']}")
        print(f"   - 对话对数: {pipeline.stats['final_pairs']}")
    
    @patch('src.ai_topic_analyzer.AITopicAnalyzer.analyze_batch')
    def test_real_data_message_types(self, mock_ai_analyze, config, real_data_dir):
        """
        测试真实数据中的各种消息类型处理
        """
        mock_ai_analyze.side_effect = create_mock_ai_analyze_batch()
        
        pipeline = DatasetPipeline(config)
        pipeline.run()
        
        filter_rate = (pipeline.stats['valid_messages'] / pipeline.stats['total_messages'] * 100) \
            if pipeline.stats['total_messages'] > 0 else 0
        
        print(f"\n📊 消息过滤统计:")
        print(f"   - 总消息数: {pipeline.stats['total_messages']}")
        print(f"   - 有效消息数: {pipeline.stats['valid_messages']}")
        print(f"   - 过滤率: {filter_rate:.1f}%")
        
        assert 0 < filter_rate <= 100, "过滤率应该在合理范围内"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

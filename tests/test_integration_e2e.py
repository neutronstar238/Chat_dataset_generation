"""
端到端集成测试

测试完整的数据集生成流程，从加载聊天记录文件到生成最终的训练数据集。
"""

import pytest
import os
import json
import tempfile
from unittest.mock import patch, MagicMock
from src.config_manager import ConfigManager
from src.dataset_pipeline import DatasetPipeline


def create_mock_ai_analyze_batch():
    """创建通用的 AI 分析 mock 函数"""
    def mock_ai_analyze_batch(topics, max_workers=1, progress_callback=None):
        """模拟AI分析主题并提炼对话对，通过 is_send 区分发送方"""
        from src.data_models import DialoguePair, DialogueMetadata
        pairs = []
        
        for topic in topics:
            messages = topic.messages
            for i in range(len(messages) - 1):
                msg1 = messages[i]
                msg2 = messages[i + 1]
                
                # 通过 is_send 区分：0=对方，1=我
                if msg1.is_send != msg2.is_send:
                    if msg1.is_send == 0:
                        instruction = msg1.content
                        output = msg2.content
                    else:
                        instruction = msg2.content
                        output = msg1.content
                    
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


class TestEndToEndIntegration:
    """端到端集成测试"""
    
    @pytest.fixture
    def temp_dir(self):
        """创建临时目录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    @pytest.fixture
    def sample_chat_file(self, temp_dir):
        """
        创建示例聊天记录文件
        
        模拟聊天记录JSON文件结构，包含：
        - 多种类型的消息（文本、图片、文件、表情等）
        - 双向对话（通过 isSend 区分）
        """
        chat_data = {
            "messages": [
                # 图片消息 - 应该被过滤
                {
                    "localId": 1,
                    "createTime": 1700000001,
                    "formattedTime": "2023-11-15 10:00:01",
                    "type": "图片消息",
                    "localType": 3,
                    "content": "[图片]",
                    "isSend": 0,
                    "senderDisplayName": "对方"
                },
                # 对方问 - 我答 (对话对1)
                {
                    "localId": 2,
                    "createTime": 1700000002,
                    "formattedTime": "2023-11-15 10:00:02",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "你好吗？最近怎么样？",
                    "isSend": 0,
                    "senderDisplayName": "测试好友"
                },
                {
                    "localId": 3,
                    "createTime": 1700000003,
                    "formattedTime": "2023-11-15 10:00:03",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "我很好，谢谢！最近在忙项目。",
                    "isSend": 1,
                    "senderDisplayName": "我"
                },
                # 文件消息 - 应该被过滤
                {
                    "localId": 4,
                    "createTime": 1700000004,
                    "formattedTime": "2023-11-15 10:00:04",
                    "type": "文件消息",
                    "localType": 25769803825,
                    "content": "[文件] test.pdf",
                    "isSend": 1,
                    "senderDisplayName": "我"
                },
                # 我问 - 对方答 (对话对2)
                {
                    "localId": 5,
                    "createTime": 1700000005,
                    "formattedTime": "2023-11-15 10:00:05",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "周末有空吗？一起出去玩？",
                    "isSend": 1,
                    "senderDisplayName": "我"
                },
                {
                    "localId": 6,
                    "createTime": 1700000006,
                    "formattedTime": "2023-11-15 10:00:06",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "好啊！我周末有空，去哪里玩？",
                    "isSend": 0,
                    "senderDisplayName": "测试好友"
                },
                # 动画表情 - 应该被过滤
                {
                    "localId": 7,
                    "createTime": 1700000007,
                    "formattedTime": "2023-11-15 10:00:07",
                    "type": "动画表情",
                    "localType": 47,
                    "content": "[动画表情]",
                    "isSend": 0,
                    "senderDisplayName": "测试好友"
                },
                # 对方问 - 我答 (对话对3)
                {
                    "localId": 8,
                    "createTime": 1700000008,
                    "formattedTime": "2023-11-15 10:00:08",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "你的项目进展怎么样了？",
                    "isSend": 0,
                    "senderDisplayName": "测试好友"
                },
                {
                    "localId": 9,
                    "createTime": 1700000009,
                    "formattedTime": "2023-11-15 10:00:09",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "进展不错，已经完成了大部分功能，下周准备测试。",
                    "isSend": 1,
                    "senderDisplayName": "我"
                },
                # 空内容消息 - 应该被过滤
                {
                    "localId": 10,
                    "createTime": 1700000010,
                    "formattedTime": "2023-11-15 10:00:10",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "   ",
                    "isSend": 1,
                    "senderDisplayName": "我"
                },
                # 我问 - 对方答 (对话对4)
                {
                    "localId": 11,
                    "createTime": 1700000011,
                    "formattedTime": "2023-11-15 10:00:11",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "你最近在学什么新技术？",
                    "isSend": 1,
                    "senderDisplayName": "我"
                },
                {
                    "localId": 12,
                    "createTime": 1700000012,
                    "formattedTime": "2023-11-15 10:00:12",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "我在学Python和机器学习，感觉很有意思！",
                    "isSend": 0,
                    "senderDisplayName": "测试好友"
                },
                # 引用消息 - 应该被过滤
                {
                    "localId": 13,
                    "createTime": 1700000013,
                    "formattedTime": "2023-11-15 10:00:13",
                    "type": "引用消息",
                    "localType": 244813135921,
                    "content": "确实很有意思",
                    "isSend": 1,
                    "senderDisplayName": "我"
                },
                # 对方问 - 我答 (对话对5 - 短对话，可能被过滤)
                {
                    "localId": 14,
                    "createTime": 1700000014,
                    "formattedTime": "2023-11-15 10:00:14",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "在吗？",
                    "isSend": 0,
                    "senderDisplayName": "测试好友"
                },
                {
                    "localId": 15,
                    "createTime": 1700000015,
                    "formattedTime": "2023-11-15 10:00:15",
                    "type": "文本消息",
                    "localType": 1,
                    "content": "在",
                    "isSend": 1,
                    "senderDisplayName": "我"
                }
            ]
        }
        
        file_path = os.path.join(temp_dir, "test_chat_record.json")
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(chat_data, f, ensure_ascii=False, indent=2)
        
        return file_path
    
    @pytest.fixture
    def config(self, temp_dir, sample_chat_file):
        """创建测试配置"""
        config = ConfigManager()
        config.data_dir = temp_dir
        config.output_file = os.path.join(temp_dir, "training_dataset.json")
        config.ai_api_key = "test_api_key"
        config.ai_api_endpoint = "https://test.api.com"
        config.ai_model = "test-model"
        config.max_retries = 1
        config.concurrent_requests = 1
        config.enable_emoji_cleaning = False
        config.enable_deduplication = True
        config.min_message_length = 2
        return config
    
    @patch('src.ai_topic_analyzer.AITopicAnalyzer.analyze_batch')
    def test_complete_pipeline_flow(self, mock_ai_analyze, config, sample_chat_file):
        """
        测试完整的数据集生成流程
        
        验证点：
        1. 成功加载聊天记录文件
        2. 正确过滤无效消息（图片、文件、表情等）
        3. 正确提取对话对
        4. AI处理正常工作
        5. 数据质量增强（去重、过滤短对话）
        6. 生成符合Qwen格式的数据集文件（直接数组，无元数据包装）
        """
        mock_ai_analyze.side_effect = create_mock_ai_analyze_batch()
        
        pipeline = DatasetPipeline(config)
        pipeline.run()
        
        assert pipeline.stats['total_files'] == 1, "应该扫描到1个文件"
        assert pipeline.stats['loaded_files'] == 1, "应该成功加载1个文件"
        assert pipeline.stats['total_messages'] == 15, "总消息数应该是15"
        
        # 有效消息：localId 2,3,5,6,8,9,11,12,14,15 = 10条，localId 13被过滤 = 9条
        assert pipeline.stats['valid_messages'] == 9, "应该有9条有效文本消息"
        
        assert pipeline.stats['extracted_pairs'] >= 4, "应该至少提取到4个对话对"
        
        assert os.path.exists(config.output_file), "输出文件应该存在"
        
        # 验证输出为直接列表（无metadata包装）
        with open(config.output_file, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        assert isinstance(dataset, list), "数据集应该是直接列表"
        assert len(dataset) >= 3, "应该至少有3个训练条目（过滤短对话后）"
        
        for entry in dataset:
            assert 'instruction' in entry, "每个条目应该有instruction字段"
            assert 'input' in entry, "每个条目应该有input字段"
            assert 'output' in entry, "每个条目应该有output字段"
            assert entry['input'] == "", "input字段应该为空字符串"
            assert len(entry['instruction']) >= 2, "instruction长度应该>=2"
            assert len(entry['output']) >= 2, "output长度应该>=2"
        
        all_content = ' '.join([e['instruction'] + ' ' + e['output'] for e in dataset])
        assert "你好吗" in all_content or "周末有空吗" in all_content or "项目" in all_content, \
            "对话对应该包含预期的内容"
    
    @patch('src.ai_topic_analyzer.AITopicAnalyzer.analyze_batch')
    def test_output_file_format_compliance(self, mock_ai_analyze, config, sample_chat_file):
        """
        测试输出文件格式符合Qwen3:14b要求
        """
        mock_ai_analyze.side_effect = create_mock_ai_analyze_batch()
        
        pipeline = DatasetPipeline(config)
        pipeline.run()
        
        with open(config.output_file, 'r', encoding='utf-8') as f:
            content = f.read()
            dataset = json.loads(content)
        
        assert '\n' in content, "JSON应该是格式化的（包含换行）"
        assert '  ' in content, "JSON应该有缩进"
        
        assert isinstance(dataset, list), "输出应该是直接列表"
        
        for entry in dataset:
            assert isinstance(entry['instruction'], str)
            assert isinstance(entry['input'], str)
            assert isinstance(entry['output'], str)
            assert entry['instruction'].strip() != ""
            assert entry['output'].strip() != ""
    
    def test_empty_directory_handling(self, config):
        """测试空目录处理"""
        with tempfile.TemporaryDirectory() as empty_dir:
            config.data_dir = empty_dir
            config.output_file = os.path.join(empty_dir, "output.json")
            
            pipeline = DatasetPipeline(config)
            pipeline.run()
            
            assert pipeline.stats['total_files'] == 0
            assert pipeline.stats['loaded_files'] == 0
            assert pipeline.stats['total_messages'] == 0
            assert pipeline.stats['valid_messages'] == 0
            assert pipeline.stats['extracted_pairs'] == 0
    
    def test_invalid_json_file_handling(self, config):
        """测试无效JSON文件处理"""
        invalid_file = os.path.join(config.data_dir, "invalid.json")
        with open(invalid_file, 'w', encoding='utf-8') as f:
            f.write("这不是有效的JSON内容{{{")
        
        pipeline = DatasetPipeline(config)
        pipeline.run()
        
        assert pipeline.stats['total_files'] >= 1
        assert pipeline.stats['loaded_files'] == 0 or pipeline.stats['loaded_files'] < pipeline.stats['total_files']
    
    @patch('src.ai_topic_analyzer.AITopicAnalyzer.analyze_batch')
    def test_data_quality_enhancement(self, mock_ai_analyze, config, sample_chat_file):
        """测试数据质量增强功能"""
        mock_ai_analyze.side_effect = create_mock_ai_analyze_batch()
        
        pipeline = DatasetPipeline(config)
        pipeline.run()
        
        with open(config.output_file, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        for entry in dataset:
            assert len(entry['instruction']) >= config.min_message_length
            assert len(entry['output']) >= config.min_message_length
        
        seen = set()
        for entry in dataset:
            key = (entry['instruction'], entry['output'])
            assert key not in seen, "不应该有重复的对话对"
            seen.add(key)
    
    @patch('src.ai_topic_analyzer.AITopicAnalyzer.analyze_batch')
    def test_statistics_accuracy(self, mock_ai_analyze, config, sample_chat_file):
        """测试统计信息的准确性"""
        mock_ai_analyze.side_effect = create_mock_ai_analyze_batch()
        
        pipeline = DatasetPipeline(config)
        pipeline.run()
        
        stats = pipeline.stats
        
        assert stats['loaded_files'] <= stats['total_files']
        assert stats['valid_messages'] <= stats['total_messages']
        assert stats['extracted_pairs'] <= stats['valid_messages']
        assert stats['final_pairs'] <= stats['extracted_pairs']
        
        with open(config.output_file, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        assert len(dataset) == stats['final_pairs'], \
            "输出文件中的数据量应该与final_pairs统计一致"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

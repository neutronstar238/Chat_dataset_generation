"""DatasetPipeline integration tests for anonymized chat records."""

import json
import os
import tempfile
from unittest.mock import patch

from src.config_manager import ConfigManager
from src.data_models import DialogueMetadata, DialoguePair
from src.dataset_pipeline import DatasetPipeline


def make_config(temp_dir: str) -> ConfigManager:
    config = ConfigManager()
    config.data_dir = temp_dir
    config.output_file = os.path.join(temp_dir, "output.json")
    config.ai_api_key = "test_key"
    config.ai_api_endpoint = "https://test.api.com"
    config.ai_model = "test-model"
    config.max_retries = 1
    config.concurrent_requests = 1
    config.time_gap_threshold = 2
    config.min_messages_per_topic = 3
    config.enable_emoji_cleaning = False
    config.enable_deduplication = True
    config.enable_desensitization = True
    config.min_message_length = 2
    return config


def write_sample_chat(temp_dir: str) -> str:
    chat_data = {
        "session": {
            "account": "account_test123",
            "nickname": "张三",
            "remark": "同学张三",
            "displayName": "张三",
        },
        "messages": [
            {
                "localId": 1,
                "createTime": 1000,
                "formattedTime": "2024-01-01 10:00:00",
                "type": "text",
                "localType": 1,
                "content": "张三，你好吗？",
                "isSend": 0,
                "senderDisplayName": "张三",
            },
            {
                "localId": 2,
                "createTime": 1001,
                "formattedTime": "2024-01-01 10:00:01",
                "type": "text",
                "localType": 1,
                "content": "我很好，谢谢！",
                "isSend": 1,
                "senderDisplayName": "我",
            },
            {
                "localId": 3,
                "createTime": 1002,
                "formattedTime": "2024-01-01 10:00:02",
                "type": "text",
                "localType": 1,
                "content": "电话是13812345678",
                "isSend": 1,
                "senderDisplayName": "我",
            },
            {
                "localId": 4,
                "createTime": 1003,
                "formattedTime": "2024-01-01 10:00:03",
                "type": "text",
                "localType": 1,
                "content": "收到",
                "isSend": 0,
                "senderDisplayName": "张三",
            },
        ],
    }

    file_path = os.path.join(temp_dir, "test_chat.json")
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(chat_data, handle, ensure_ascii=False)
    return file_path


def make_pair(instruction: str, output: str) -> DialoguePair:
    return DialoguePair(
        instruction=instruction,
        input="",
        output=output,
        metadata=DialogueMetadata(
            topic_id="topic_001",
            timestamp=1000,
            formatted_time="2024-01-01 10:00:00",
            source="topic_analysis",
        ),
    )


class TestDatasetPipeline:
    def test_pipeline_initialization(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = make_config(temp_dir)
            pipeline = DatasetPipeline(config)

            assert pipeline.config == config
            assert pipeline.file_loader is not None
            assert pipeline.message_filter is not None
            assert pipeline.topic_grouper is not None
            assert pipeline.ai_topic_analyzer is not None
            assert pipeline.quality_enhancer.enable_desensitization is True
            assert pipeline.stats["total_files"] == 0

    def test_load_and_filter_records_are_anonymized(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            write_sample_chat(temp_dir)
            pipeline = DatasetPipeline(make_config(temp_dir))

            records = pipeline._load_chat_records()
            valid_messages = pipeline._filter_messages(records)

            assert len(records) == 1
            assert len(valid_messages) == 4
            joined = "\n".join(message.content for message in valid_messages)
            assert "张三" not in joined
            assert "13812345678" not in joined
            assert "[姓名]" in joined
            assert "[手机号]" in joined
            assert {message.sender_display_name for message in valid_messages} == {"我", "对方"}

    @patch("src.ai_topic_analyzer.AITopicAnalyzer.analyze_batch")
    def test_extract_dialogue_pairs(self, mock_analyze_batch):
        with tempfile.TemporaryDirectory() as temp_dir:
            write_sample_chat(temp_dir)
            mock_analyze_batch.return_value = [
                make_pair("你好吗？", "我很好，谢谢！"),
                make_pair("电话是多少？", "电话是[手机号]"),
            ]

            pipeline = DatasetPipeline(make_config(temp_dir))
            records = pipeline._load_chat_records()
            messages = pipeline._filter_messages(records)
            pairs = pipeline._extract_dialogue_pairs(messages)

            assert len(pairs) == 2
            assert pipeline.stats["topic_groups"] == 1
            assert pipeline.stats["extracted_pairs"] == 2

    def test_enhance_quality_deduplicates_and_desensitizes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = DatasetPipeline(make_config(temp_dir))
            pairs = [
                make_pair("电话是13812345678", "邮箱 test@example.com"),
                make_pair("电话是13812345678", "邮箱 test@example.com"),
                make_pair("问题2", "回答2"),
            ]

            enhanced = pipeline._enhance_quality(pairs)
            dumped = json.dumps([pair.__dict__ for pair in enhanced], ensure_ascii=False, default=str)

            assert len(enhanced) == 2
            assert "13812345678" not in dumped
            assert "test@example.com" not in dumped
            assert "[手机号]" in dumped
            assert "[邮箱]" in dumped

    def test_generate_dataset_writes_plain_list(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = make_config(temp_dir)
            pipeline = DatasetPipeline(config)

            pipeline._generate_dataset([make_pair("测试问题", "测试回答")])

            with open(config.output_file, "r", encoding="utf-8") as handle:
                dataset = json.load(handle)

            assert dataset == [{"instruction": "测试问题", "input": "", "output": "测试回答"}]

    @patch("src.ai_topic_analyzer.AITopicAnalyzer.analyze_topic")
    @patch("src.ai_topic_analyzer.AITopicAnalyzer.analyze_batch")
    def test_pipeline_run_complete_flow(self, mock_analyze_batch, mock_analyze_topic):
        with tempfile.TemporaryDirectory() as temp_dir:
            write_sample_chat(temp_dir)
            mock_analyze_topic.return_value = []
            mock_analyze_batch.return_value = [
                make_pair("你好吗？", "我很好，谢谢！"),
                make_pair("联系方式？", "电话是13812345678"),
            ]

            config = make_config(temp_dir)
            pipeline = DatasetPipeline(config)
            pipeline.run()

            assert pipeline.stats["total_files"] == 1
            assert pipeline.stats["loaded_files"] == 1
            assert pipeline.stats["valid_messages"] == 4
            assert pipeline.stats["final_pairs"] == 2

            with open(config.output_file, "r", encoding="utf-8") as handle:
                dataset = json.load(handle)

            dumped = json.dumps(dataset, ensure_ascii=False)
            assert isinstance(dataset, list)
            assert "13812345678" not in dumped
            assert "[手机号]" in dumped

    def test_pipeline_empty_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = DatasetPipeline(make_config(temp_dir))
            pipeline.run()

            assert pipeline.stats["total_files"] == 0
            assert pipeline.stats["loaded_files"] == 0

    @patch("src.ai_topic_analyzer.AITopicAnalyzer.analyze_topic")
    def test_api_connectivity_success(self, mock_analyze_topic):
        with tempfile.TemporaryDirectory() as temp_dir:
            mock_analyze_topic.return_value = []
            pipeline = DatasetPipeline(make_config(temp_dir))

            assert pipeline._test_api_connectivity() is True
            call_args = mock_analyze_topic.call_args
            assert len(call_args.args) == 1
            assert call_args.args[0].message_count == 3

    @patch("src.ai_topic_analyzer.AITopicAnalyzer.analyze_topic")
    def test_api_connectivity_failure(self, mock_analyze_topic):
        with tempfile.TemporaryDirectory() as temp_dir:
            mock_analyze_topic.side_effect = Exception("API连接失败")
            pipeline = DatasetPipeline(make_config(temp_dir))

            assert pipeline._test_api_connectivity() is False

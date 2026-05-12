"""Optional real-API end-to-end tests.

These tests are skipped by default because they call a paid/remote API. Enable
them explicitly with RUN_REAL_API_TESTS=1 when validating a live configuration.
"""

import json
import os
import tempfile
from datetime import datetime

import pytest

from src.config_manager import ConfigManager
from src.dataset_pipeline import DatasetPipeline


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_REAL_API_TESTS") != "1",
    reason="真实API测试默认跳过；设置 RUN_REAL_API_TESTS=1 后手动运行",
)


def write_sample_chat(temp_dir: str) -> str:
    base_time = int(datetime.now().timestamp())
    private_name = "测试好友"
    payload = {
        "session": {
            "nickname": private_name,
            "remark": f"同学{private_name}",
            "displayName": private_name,
            "account": "account_private_friend",
        },
        "messages": [
            {
                "localId": 1,
                "createTime": base_time,
                "formattedTime": datetime.fromtimestamp(base_time).strftime("%Y-%m-%d %H:%M:%S"),
                "type": "text",
                "localType": 1,
                "content": "周末有空吗？",
                "isSend": 0,
                "senderDisplayName": private_name,
            },
            {
                "localId": 2,
                "createTime": base_time + 30,
                "formattedTime": datetime.fromtimestamp(base_time + 30).strftime("%Y-%m-%d %H:%M:%S"),
                "type": "text",
                "localType": 1,
                "content": "有空，怎么了？",
                "isSend": 1,
                "senderDisplayName": "我",
            },
            {
                "localId": 3,
                "createTime": base_time + 60,
                "formattedTime": datetime.fromtimestamp(base_time + 60).strftime("%Y-%m-%d %H:%M:%S"),
                "type": "text",
                "localType": 1,
                "content": "想去图书馆学习，一起吗？",
                "isSend": 0,
                "senderDisplayName": private_name,
            },
            {
                "localId": 4,
                "createTime": base_time + 120,
                "formattedTime": datetime.fromtimestamp(base_time + 120).strftime("%Y-%m-%d %H:%M:%S"),
                "type": "text",
                "localType": 1,
                "content": "可以，上午9点见。",
                "isSend": 1,
                "senderDisplayName": "我",
            },
            {
                "localId": 5,
                "createTime": base_time + 180,
                "formattedTime": datetime.fromtimestamp(base_time + 180).strftime("%Y-%m-%d %H:%M:%S"),
                "type": "text",
                "localType": 1,
                "content": "我的电话是13812345678，邮箱 test@example.com",
                "isSend": 0,
                "senderDisplayName": private_name,
            },
        ],
    }

    file_path = os.path.join(temp_dir, "sample_chat.json")
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return file_path


def make_live_config(temp_dir: str) -> ConfigManager:
    config = ConfigManager()
    config.load_from_env()
    config.data_dir = temp_dir
    config.output_file = os.path.join(temp_dir, "live_output.json")
    config.max_retries = 2
    config.concurrent_requests = 1
    config.enable_emoji_cleaning = False
    config.enable_deduplication = True
    config.enable_desensitization = True
    config.min_message_length = 2
    config.time_gap_threshold = 2
    config.min_messages_per_topic = 3
    return config


def test_complete_flow_with_real_api():
    with tempfile.TemporaryDirectory() as temp_dir:
        write_sample_chat(temp_dir)
        config = make_live_config(temp_dir)

        if not config.validate():
            pytest.skip("需要有效的 .env API 配置才能运行真实API测试")

        pipeline = DatasetPipeline(config)
        pipeline.run()

        assert os.path.exists(config.output_file)
        with open(config.output_file, "r", encoding="utf-8") as handle:
            dataset = json.load(handle)

        assert isinstance(dataset, list)
        assert len(dataset) > 0
        for entry in dataset:
            assert set(entry.keys()) == {"instruction", "input", "output"}
            assert entry["input"] == ""
            assert entry["instruction"].strip()
            assert entry["output"].strip()

        dumped = json.dumps(dataset, ensure_ascii=False)
        assert "测试好友" not in dumped
        assert "account_private_friend" not in dumped
        assert "13812345678" not in dumped
        assert "test@example.com" not in dumped

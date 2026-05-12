"""FileLoader tests for platform-neutral, anonymized chat records."""

import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from src.data_models import ChatRecord, Message
from src.file_loader import FileLoader


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class TestFileLoader:
    def test_scan_files_only_returns_json(self, tmp_path):
        write_json(tmp_path / "chat.json", {"messages": []})
        (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

        files = FileLoader(str(tmp_path)).scan_files()

        assert files == [str(tmp_path / "chat.json")]

    def test_scan_files_nonexistent_directory(self):
        with pytest.raises(FileNotFoundError):
            FileLoader("nonexistent_directory").scan_files()

    def test_load_file_accepts_session_payload_but_drops_identity(self, tmp_path):
        file_path = tmp_path / "chat.json"
        write_json(
            file_path,
            {
                "session": {
                    "account": "account_private_123",
                    "nickname": "张三",
                    "remark": "同学张三",
                    "displayName": "张三",
                },
                "messages": [
                    {
                        "localId": 1,
                        "createTime": 1710000000000,
                        "type": "text",
                        "content": "张三的电话是13812345678，账号IDaccount_private_123",
                        "isSend": 0,
                        "senderDisplayName": "张三",
                    },
                    {
                        "localId": 2,
                        "createTime": "2024-03-09 16:00:01",
                        "type": "text",
                        "content": "我发到 test@example.com",
                        "isSend": 1,
                        "senderDisplayName": "我",
                    },
                ],
            },
        )

        record = FileLoader(str(tmp_path)).load_file(str(file_path))

        assert isinstance(record, ChatRecord)
        assert len(record.messages) == 2
        assert not hasattr(record, "session")

        first = record.messages[0]
        assert isinstance(first, Message)
        assert first.create_time == 1710000000
        assert first.sender_display_name == "对方"
        assert first.is_send == 0
        assert "张三" not in first.content
        assert "13812345678" not in first.content
        assert "account_private_123" not in first.content
        assert "聊天平台" not in first.content
        assert "[姓名]" in first.content
        assert "[手机号]" in first.content

        second = record.messages[1]
        assert second.is_send == 1
        assert second.sender_display_name == "我"
        assert "test@example.com" not in second.content
        assert "[邮箱]" in second.content

    def test_load_file_accepts_direct_array_and_generic_fields(self, tmp_path):
        file_path = tmp_path / "generic.json"
        write_json(
            file_path,
            [
                {
                    "id": "7",
                    "timestamp": "2024-01-01T10:00:00",
                    "messageType": "text",
                    "text": "普通聊天内容",
                    "role": "me",
                }
            ],
        )

        record = FileLoader(str(tmp_path)).load_file(str(file_path))

        assert record is not None
        assert len(record.messages) == 1
        assert record.messages[0].local_id == 7
        assert record.messages[0].local_type == 1
        assert record.messages[0].is_send == 1
        assert record.messages[0].content == "普通聊天内容"

    def test_load_file_missing_messages_returns_none(self, tmp_path):
        file_path = tmp_path / "invalid.json"
        write_json(file_path, {"session": {"nickname": "张三"}})

        assert FileLoader(str(tmp_path)).load_file(str(file_path)) is None

    def test_load_all_skips_invalid_json(self, tmp_path):
        write_json(tmp_path / "valid.json", {"messages": [{"content": "你好", "type": "text"}]})
        (tmp_path / "invalid.json").write_text("{ invalid", encoding="utf-8")

        records = FileLoader(str(tmp_path)).load_all()

        assert len(records) == 1
        assert records[0].messages[0].content == "你好"


class TestFileLoaderProperties:
    @given(json_count=st.integers(min_value=0, max_value=10), other_count=st.integers(min_value=0, max_value=10))
    @settings(max_examples=30, deadline=None)
    def test_file_scanning_correctness(self, json_count, other_count):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            for index in range(json_count):
                write_json(temp_path / f"chat_{index}.json", {"messages": []})
            for index in range(other_count):
                (temp_path / f"note_{index}.txt").write_text("ignore", encoding="utf-8")

            scanned = FileLoader(str(temp_path)).scan_files()

            assert len(scanned) == json_count
            assert all(path.endswith(".json") for path in scanned)
            assert all(Path(path).exists() for path in scanned)

    @given(
        messages=st.lists(
            st.fixed_dictionaries(
                {
                    "content": st.text(min_size=1, max_size=80),
                    "type": st.just("text"),
                    "isSend": st.booleans(),
                }
            ),
            min_size=0,
            max_size=10,
        )
    )
    @settings(max_examples=30, deadline=None)
    def test_valid_payloads_load_without_identity_fields(self, messages):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            file_path = temp_path / "chat.json"
            write_json(
                file_path,
                {
                    "session": {"account": "account_secret_12345", "nickname": "李四"},
                    "messages": messages,
                },
            )

            record = FileLoader(str(temp_path)).load_file(str(file_path))

            assert isinstance(record, ChatRecord)
            assert len(record.messages) == len(messages)
            assert not hasattr(record, "session")
            for message in record.messages:
                assert isinstance(message, Message)
                assert message.sender_display_name in {"我", "对方"}
                assert "account_secret_12345" not in message.content
                assert "李四" not in message.content

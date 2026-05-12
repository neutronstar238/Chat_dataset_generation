"""DatasetGenerator tests for pure Qwen training arrays."""

import json
import os
import tempfile

from hypothesis import given, settings, strategies as st

from src.data_models import DialogueMetadata, DialoguePair
from src.dataset_generator import DatasetGenerator


def make_pair(instruction: str, output: str, input_text: str = "") -> DialoguePair:
    return DialoguePair(
        instruction=instruction,
        input=input_text,
        output=output,
        metadata=DialogueMetadata(
            topic_id="topic_001",
            timestamp=1000,
            formatted_time="2024-01-01 10:00:00",
            source="topic_analysis",
        ),
    )


class TestDatasetGeneratorProperties:
    @given(
        st.lists(
            st.tuples(
                st.text(min_size=1, max_size=120).filter(lambda value: bool(value.strip())),
                st.text(min_size=1, max_size=120).filter(lambda value: bool(value.strip())),
            ),
            min_size=1,
            max_size=30,
        )
    )
    @settings(max_examples=30, deadline=None)
    def test_qwen_format_is_pure_array(self, dialogue_data):
        generator = DatasetGenerator(output_file="unused.json")
        pairs = [make_pair(instruction, output) for instruction, output in dialogue_data]

        formatted = generator.format_for_qwen(pairs)

        assert len(formatted) == len(pairs)
        for entry in formatted:
            assert set(entry.keys()) == {"instruction", "input", "output"}
            assert isinstance(entry["instruction"], str)
            assert isinstance(entry["input"], str)
            assert isinstance(entry["output"], str)
            assert entry["instruction"].strip()
            assert entry["output"].strip()

    @given(phone=st.from_regex(r"1[3-9]\d{9}", fullmatch=True))
    @settings(max_examples=20, deadline=None)
    def test_output_is_desensitized(self, phone):
        generator = DatasetGenerator(output_file="unused.json")
        pairs = [make_pair(f"电话是{phone}", "邮箱 test@example.com，账号ID: account_secret_12345")]

        formatted = generator.format_for_qwen(pairs)
        dumped = json.dumps(formatted, ensure_ascii=False)

        assert phone not in dumped
        assert "test@example.com" not in dumped
        assert "account_secret_12345" not in dumped
        assert "账号ID: account_secret_12345" not in dumped
        assert "[手机号]" in dumped
        assert "[邮箱]" in dumped


class TestDatasetGenerator:
    def test_format_for_qwen_basic(self):
        generator = DatasetGenerator(output_file="unused.json")
        formatted = generator.format_for_qwen(
            [
                make_pair("你好吗？", "我很好，谢谢！"),
                make_pair("今天天气怎么样？", "天气很好"),
            ]
        )

        assert formatted == [
            {"instruction": "你好吗？", "input": "", "output": "我很好，谢谢！"},
            {"instruction": "今天天气怎么样？", "input": "", "output": "天气很好"},
        ]

    def test_format_for_qwen_skips_empty_after_cleaning(self):
        generator = DatasetGenerator(output_file="unused.json")

        formatted = generator.format_for_qwen([make_pair("", "回答"), make_pair("问题", "")])

        assert formatted == []

    def test_generate_saves_plain_list_without_metadata(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as temp:
            output_file = temp.name

        try:
            generator = DatasetGenerator(output_file=output_file)
            generator.generate([make_pair("测试问题", "测试回答")], metadata={"ignored": True})

            with open(output_file, "r", encoding="utf-8") as handle:
                dataset = json.load(handle)

            assert isinstance(dataset, list)
            assert dataset == [{"instruction": "测试问题", "input": "", "output": "测试回答"}]
        finally:
            if os.path.exists(output_file):
                os.remove(output_file)

    def test_save_creates_directory(self, tmp_path):
        output_file = tmp_path / "nested" / "dataset.json"
        generator = DatasetGenerator(output_file=str(output_file))

        generator.save([{"instruction": "A", "input": "", "output": "B"}])

        assert output_file.exists()

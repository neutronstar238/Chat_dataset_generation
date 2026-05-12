"""ConfigManager tests for platform-neutral chat dataset generation."""

import os
import tempfile

from hypothesis import given, settings, strategies as st

from src.config_manager import ConfigManager


config_field_strategy = st.one_of(
    st.none(),
    st.just(""),
    st.just("   "),
    st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), min_size=1, max_size=50),
)


def clear_env() -> None:
    for key in [
        "DATA_DIR",
        "OUTPUT_FILE",
        "AI_API_KEY",
        "AI_API_ENDPOINT",
        "AI_MODEL",
        "ENABLE_DESENSITIZATION",
    ]:
        os.environ.pop(key, None)


def write_env(**values) -> str:
    fd, env_file = tempfile.mkstemp(suffix=".env", text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for key, value in values.items():
            if value is not None:
                handle.write(f"{key}={value}\n")
    return env_file


@given(
    data_dir=config_field_strategy,
    output_file=config_field_strategy,
    ai_api_key=config_field_strategy,
    ai_api_endpoint=config_field_strategy,
    ai_model=config_field_strategy,
)
@settings(max_examples=50, deadline=None)
def test_config_validation_completeness(data_dir, output_file, ai_api_key, ai_api_endpoint, ai_model):
    clear_env()
    env_file = write_env(
        DATA_DIR=data_dir,
        OUTPUT_FILE=output_file,
        AI_API_KEY=ai_api_key,
        AI_API_ENDPOINT=ai_api_endpoint,
        AI_MODEL=ai_model,
    )

    try:
        config = ConfigManager(env_file=env_file)
        config.load_from_env()

        def valid(value):
            return value is not None and isinstance(value, str) and value.strip() != ""

        expected = all(valid(value) for value in [data_dir, output_file, ai_api_key, ai_api_endpoint, ai_model])
        assert config.validate() is expected
    finally:
        os.unlink(env_file)


def test_config_validation_with_all_valid_fields():
    clear_env()
    env_file = write_env(
        DATA_DIR="./data",
        OUTPUT_FILE="./output.json",
        AI_API_KEY="sk-test123",
        AI_API_ENDPOINT="https://api.example.com",
        AI_MODEL="qwen-plus",
    )

    try:
        config = ConfigManager(env_file=env_file)
        config.load_from_env()
        assert config.validate() is True
    finally:
        os.unlink(env_file)


def test_config_validation_with_missing_field():
    clear_env()
    env_file = write_env(
        DATA_DIR="./data",
        AI_API_KEY="sk-test123",
        AI_API_ENDPOINT="https://api.example.com",
        AI_MODEL="qwen-plus",
    )

    try:
        config = ConfigManager(env_file=env_file)
        config.load_from_env()
        assert config.validate() is False
    finally:
        os.unlink(env_file)


def test_config_validation_with_empty_field():
    clear_env()
    env_file = write_env(
        DATA_DIR="./data",
        OUTPUT_FILE="",
        AI_API_KEY="sk-test123",
        AI_API_ENDPOINT="https://api.example.com",
        AI_MODEL="qwen-plus",
    )

    try:
        config = ConfigManager(env_file=env_file)
        config.load_from_env()
        assert config.validate() is False
    finally:
        os.unlink(env_file)


def test_boolean_defaults_and_summary_mask_secret():
    clear_env()
    env_file = write_env(
        DATA_DIR="./data",
        OUTPUT_FILE="./output.json",
        AI_API_KEY="sk-test123",
        AI_API_ENDPOINT="https://api.example.com",
        AI_MODEL="qwen-plus",
    )

    try:
        config = ConfigManager(env_file=env_file)
        config.load_from_env()
        summary = config.get_summary()

        assert config.enable_desensitization is True
        assert summary["enable_desensitization"] is True
        assert summary["ai_api_key"] == "***t123"
    finally:
        os.unlink(env_file)


def test_desensitization_can_be_disabled_explicitly():
    clear_env()
    env_file = write_env(
        DATA_DIR="./data",
        OUTPUT_FILE="./output.json",
        AI_API_KEY="sk-test123",
        AI_API_ENDPOINT="https://api.example.com",
        AI_MODEL="qwen-plus",
        ENABLE_DESENSITIZATION="false",
    )

    try:
        config = ConfigManager(env_file=env_file)
        config.load_from_env()
        assert config.enable_desensitization is False
    finally:
        os.unlink(env_file)

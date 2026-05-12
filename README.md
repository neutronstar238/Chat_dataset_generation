# Chat Dataset Generation

将通用 JSON 聊天记录转换为可用于模型训练的纯对话数据集。项目只保留消息内容、时间和匿名角色，不保留平台名称、账号 ID、昵称、头像键、文件来源或其他个人信息。

## 目标

- 输入为平台中立的聊天记录 JSON。
- 输出为纯 `instruction/input/output` 数组，不携带 metadata 或原始身份字段。
- 默认启用隐私脱敏，真实姓名、账号、手机号、邮箱、身份证号、地址、链接和平台标识会替换为占位符。
- 发送方统一匿名为 `我` / `对方`，外部 AI 请求不会收到原始昵称或账号。

## 目录

```text
src/
  config_manager.py      配置加载和校验
  file_loader.py         JSON 聊天记录加载与匿名化
  message_filter.py      文本消息过滤和基础清理
  topic_grouper.py       按时间间隔切分聊天主题
  ai_topic_analyzer.py   AI 主题提炼
  data_quality.py        去重、短文本过滤、隐私脱敏
  dataset_generator.py   生成纯训练数据数组
  privacy.py             统一隐私清洗规则
tests/                   自动化测试
main.py                  命令行入口
```

## 配置

复制 `.env.example` 为 `.env`，填写 API 信息：

```bash
DATA_DIR=./Chat_log
OUTPUT_FILE=./training_dataset.json

AI_API_KEY=sk-your-api-key-here
AI_API_ENDPOINT=https://api.deepseek.com
AI_MODEL=deepseek-chat

TIME_GAP_THRESHOLD=2
MIN_MESSAGES_PER_TOPIC=3
MAX_RETRIES=3
CONCURRENT_REQUESTS=5
ENABLE_EMOJI_CLEANING=false
ENABLE_DEDUPLICATION=true
ENABLE_DESENSITIZATION=true
MIN_MESSAGE_LENGTH=2
```

## 输入格式

支持顶层 `messages`、顶层数组，以及带 `session` 的导出结构。身份字段只用于构建脱敏词表，不会进入输出。

```json
{
  "messages": [
    {
      "createTime": 1710000000,
      "formattedTime": "2024-03-09 16:00:00",
      "type": "text",
      "localType": 1,
      "content": "周末有空吗？",
      "isSend": 0,
      "senderDisplayName": "示例联系人"
    }
  ]
}
```

## 运行

```bash
python main.py
```

生成文件默认为纯数组：

```json
[
  {
    "instruction": "周末有空吗？",
    "input": "",
    "output": "有空，可以一起去学习。"
  }
]
```

## 测试

```bash
python -m compileall -q src main.py
python -m pytest -q
```

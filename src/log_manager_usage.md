# LogManager 使用指南

## 概述

LogManager是一个统一的日志管理类，提供清晰、美观的日志输出功能，使用emoji图标增强可读性。

## 基本使用

```python
from src.log_manager import LogManager

# 创建日志管理器实例
logger = LogManager()

# 输出信息日志
logger.info("系统初始化中...")

# 输出成功日志
logger.success("配置加载成功")

# 输出警告日志
logger.warning("发现3条无效消息")

# 输出错误日志
logger.error("文件读取失败")

# 输出错误日志（带异常）
try:
    # some code
    pass
except Exception as e:
    logger.error("处理失败", e)
```

## 进度显示

```python
# 显示进度条
total = 100
for i in range(total + 1):
    logger.progress(i, total, "处理消息")
```

## 文件处理日志

```python
# 输出文件处理信息
files = ["chat1.json", "chat2.json", "chat3.json"]
for i, filename in enumerate(files, 1):
    logger.file_processing(filename, i, len(files))
```

## API重试日志

```python
# 输出API重试信息
logger.api_retry(attempt=2, max_retries=3, reason="Connection timeout")
```

## 章节标题

```python
# 输出章节标题
logger.section("文件加载阶段")
```

## 统计摘要

```python
# 输出统计摘要
stats = {
    "total_files": 10,
    "valid_dialogues": 50,
    "output_file": "./output.json",
    "success": True
}
logger.summary(stats)
```

## 方法列表

| 方法 | 说明 | Emoji |
|------|------|-------|
| `info(message)` | 输出信息日志 | ℹ️ |
| `success(message)` | 输出成功日志 | ✅ |
| `warning(message)` | 输出警告日志 | ⚠️ |
| `error(message, exception)` | 输出错误日志 | ❌ |
| `progress(current, total, desc)` | 显示进度条 | 📊 |
| `summary(stats)` | 输出统计摘要 | 📈 |
| `section(title)` | 输出章节标题 | 📌 |
| `file_processing(filename, index, total)` | 输出文件处理信息 | 📂 |
| `api_retry(attempt, max_retries, reason)` | 输出API重试信息 | ⚠️ |

## 集成示例

在其他模块中使用LogManager：

```python
# file_loader.py
from src.log_manager import LogManager

class FileLoader:
    def __init__(self, data_dir: str, logger: LogManager = None):
        self.data_dir = data_dir
        self.logger = logger or LogManager()
    
    def load_all(self):
        files = self.scan_files()
        self.logger.section("文件加载阶段")
        
        for i, file_path in enumerate(files, 1):
            self.logger.file_processing(file_path, i, len(files))
            try:
                record = self.load_file(file_path)
                self.logger.success(f"成功加载: {file_path}")
            except Exception as e:
                self.logger.error(f"加载失败: {file_path}", e)
```

## 输出示例

```
============================================================
📌 聊天记录AI数据集生成系统
============================================================

[19:24:41] ℹ️  系统初始化中...
[19:24:42] ✅ 配置加载成功

============================================================
📌 文件加载阶段
============================================================

[19:24:42] ℹ️  处理文件 [1/3]: 📂 chat1.json
[19:24:43] ℹ️  处理文件 [2/3]: 📂 chat2.json
[19:24:43] ℹ️  处理文件 [3/3]: 📂 chat3.json

📊 过滤消息: [██████████████████████████████] 100/100 (100%)

[19:24:45] ⚠️  发现3条无效消息，已跳过
[19:24:46] ⚠️  AI处理失败（重试 1/3）: Connection timeout

============================================================
📈 处理统计摘要
============================================================
📊 Total Files: 3
📊 Valid Messages: 97
📂 Output File: ./training_dataset.json
✅ Success: True
============================================================
```

## 注意事项

1. LogManager使用标准输出（stdout）和标准错误（stderr）
2. 错误日志会输出到stderr，其他日志输出到stdout
3. 进度条使用`\r`实现同行更新，完成后自动换行
4. 所有输出都包含时间戳（HH:MM:SS格式）
5. 统计摘要会自动格式化键名和选择合适的emoji图标

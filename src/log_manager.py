"""
日志管理器模块

提供统一的日志输出和进度显示功能，使用emoji图标增强可读性。
"""

import sys
from typing import Optional, Dict, Any
from datetime import datetime


class LogManager:
    """
    日志管理器类
    
    负责统一管理系统的日志输出、错误处理和进度显示。
    使用emoji图标增强输出的可读性。
    """
    
    def __init__(self):
        """初始化日志管理器"""
        self._progress_bar = None
        self._last_progress = 0
    
    def info(self, message: str) -> None:
        """
        输出信息日志
        
        Args:
            message: 日志消息
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] ℹ️  {message}")
        sys.stdout.flush()
    
    def success(self, message: str) -> None:
        """
        输出成功日志
        
        Args:
            message: 日志消息
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] ✅ {message}")
        sys.stdout.flush()
    
    def warning(self, message: str) -> None:
        """
        输出警告日志
        
        Args:
            message: 日志消息
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] ⚠️  {message}")
        sys.stdout.flush()
    
    def error(self, message: str, exception: Optional[Exception] = None) -> None:
        """
        输出错误日志
        
        Args:
            message: 错误消息
            exception: 可选的异常对象
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        error_msg = f"[{timestamp}] ❌ {message}"
        
        if exception:
            error_msg += f"\n   详细信息: {type(exception).__name__}: {str(exception)}"
        
        print(error_msg, file=sys.stderr)
        sys.stderr.flush()
    
    def progress(self, current: int, total: int, desc: str = "") -> None:
        """
        显示进度信息
        
        Args:
            current: 当前进度
            total: 总数
            desc: 进度描述
        """
        if total == 0:
            percentage = 100
        else:
            percentage = int((current / total) * 100)
        
        # 创建进度条
        bar_length = 30
        filled_length = int(bar_length * current / total) if total > 0 else bar_length
        bar = '█' * filled_length + '░' * (bar_length - filled_length)
        
        # 构建进度信息
        progress_msg = f"\r📊 {desc}: [{bar}] {current}/{total} ({percentage}%)"
        
        # 输出进度（使用\r实现同行更新）
        print(progress_msg, end='', flush=True)
        
        # 如果完成，换行
        if current >= total:
            print()
    
    def summary(self, stats: Dict[str, Any]) -> None:
        """
        输出统计摘要
        
        Args:
            stats: 统计信息字典
        """
        print("\n" + "=" * 60)
        print("📈 处理统计摘要")
        print("=" * 60)
        
        for key, value in stats.items():
            # 格式化键名（将下划线替换为空格，首字母大写）
            formatted_key = key.replace('_', ' ').title()
            
            # 根据值类型选择合适的emoji
            if isinstance(value, bool):
                emoji = "✅" if value else "❌"
                print(f"{emoji} {formatted_key}: {value}")
            elif isinstance(value, (int, float)):
                if value > 0:
                    emoji = "📊"
                else:
                    emoji = "⚪"
                print(f"{emoji} {formatted_key}: {value}")
            elif isinstance(value, str):
                # 检查是否是文件路径
                if '/' in value or '\\' in value:
                    emoji = "📂"
                else:
                    emoji = "📝"
                print(f"{emoji} {formatted_key}: {value}")
            else:
                print(f"   {formatted_key}: {value}")
        
        print("=" * 60 + "\n")
    
    def section(self, title: str) -> None:
        """
        输出章节标题
        
        Args:
            title: 章节标题
        """
        print(f"\n{'=' * 60}")
        print(f"📌 {title}")
        print(f"{'=' * 60}\n")
    
    def file_processing(self, filename: str, index: int, total: int) -> None:
        """
        输出文件处理信息
        
        Args:
            filename: 文件名
            index: 当前文件索引（从1开始）
            total: 总文件数
        """
        self.info(f"处理文件 [{index}/{total}]: 📂 {filename}")
    
    def api_retry(self, attempt: int, max_retries: int, reason: str = "") -> None:
        """
        输出API重试信息
        
        Args:
            attempt: 当前重试次数
            max_retries: 最大重试次数
            reason: 重试原因
        """
        reason_msg = f": {reason}" if reason else ""
        self.warning(f"AI处理失败（重试 {attempt}/{max_retries}）{reason_msg}")

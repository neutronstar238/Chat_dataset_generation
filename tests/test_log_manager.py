"""
LogManager单元测试
"""

import pytest
import sys
from io import StringIO
from src.log_manager import LogManager


class TestLogManager:
    """LogManager类的单元测试"""
    
    def test_info_output(self, capsys):
        """测试info方法输出"""
        logger = LogManager()
        logger.info("测试信息")
        
        captured = capsys.readouterr()
        assert "ℹ️" in captured.out
        assert "测试信息" in captured.out
    
    def test_success_output(self, capsys):
        """测试success方法输出"""
        logger = LogManager()
        logger.success("操作成功")
        
        captured = capsys.readouterr()
        assert "✅" in captured.out
        assert "操作成功" in captured.out
    
    def test_warning_output(self, capsys):
        """测试warning方法输出"""
        logger = LogManager()
        logger.warning("警告信息")
        
        captured = capsys.readouterr()
        assert "⚠️" in captured.out
        assert "警告信息" in captured.out
    
    def test_error_output_without_exception(self, capsys):
        """测试error方法输出（无异常）"""
        logger = LogManager()
        logger.error("错误信息")
        
        captured = capsys.readouterr()
        assert "❌" in captured.err
        assert "错误信息" in captured.err
    
    def test_error_output_with_exception(self, capsys):
        """测试error方法输出（带异常）"""
        logger = LogManager()
        exception = ValueError("测试异常")
        logger.error("发生错误", exception)
        
        captured = capsys.readouterr()
        assert "❌" in captured.err
        assert "发生错误" in captured.err
        assert "ValueError" in captured.err
        assert "测试异常" in captured.err
    
    def test_progress_output(self, capsys):
        """测试progress方法输出"""
        logger = LogManager()
        logger.progress(50, 100, "处理中")
        
        captured = capsys.readouterr()
        assert "📊" in captured.out
        assert "处理中" in captured.out
        assert "50/100" in captured.out
        assert "50%" in captured.out
    
    def test_progress_completion(self, capsys):
        """测试progress完成时的输出"""
        logger = LogManager()
        logger.progress(100, 100, "完成")
        
        captured = capsys.readouterr()
        assert "100/100" in captured.out
        assert "100%" in captured.out
    
    def test_progress_zero_total(self, capsys):
        """测试progress总数为0的情况"""
        logger = LogManager()
        logger.progress(0, 0, "空任务")
        
        captured = capsys.readouterr()
        assert "0/0" in captured.out
        assert "100%" in captured.out
    
    def test_summary_output(self, capsys):
        """测试summary方法输出"""
        logger = LogManager()
        stats = {
            "total_files": 10,
            "valid_dialogues": 50,
            "output_file": "./output.json",
            "success": True
        }
        logger.summary(stats)
        
        captured = capsys.readouterr()
        assert "📈" in captured.out
        assert "统计摘要" in captured.out
        assert "10" in captured.out
        assert "50" in captured.out
        assert "./output.json" in captured.out
    
    def test_section_output(self, capsys):
        """测试section方法输出"""
        logger = LogManager()
        logger.section("测试章节")
        
        captured = capsys.readouterr()
        assert "📌" in captured.out
        assert "测试章节" in captured.out
        assert "=" in captured.out
    
    def test_file_processing_output(self, capsys):
        """测试file_processing方法输出"""
        logger = LogManager()
        logger.file_processing("test.json", 1, 5)
        
        captured = capsys.readouterr()
        assert "📂" in captured.out
        assert "test.json" in captured.out
        assert "[1/5]" in captured.out
    
    def test_api_retry_output(self, capsys):
        """测试api_retry方法输出"""
        logger = LogManager()
        logger.api_retry(2, 3, "Connection timeout")
        
        captured = capsys.readouterr()
        assert "⚠️" in captured.out
        assert "重试 2/3" in captured.out
        assert "Connection timeout" in captured.out
    
    def test_api_retry_without_reason(self, capsys):
        """测试api_retry方法输出（无原因）"""
        logger = LogManager()
        logger.api_retry(1, 3)
        
        captured = capsys.readouterr()
        assert "重试 1/3" in captured.out

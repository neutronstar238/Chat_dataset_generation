"""
测试main.py主程序模块
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock, Mock

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import main


class TestMainProgram:
    """测试主程序功能"""
    
    def test_check_env_file_exists(self, tmp_path):
        """测试.env文件存在时的检查"""
        # 创建临时.env文件
        env_file = tmp_path / ".env"
        env_file.write_text("TEST=value")
        
        # 切换到临时目录
        original_dir = os.getcwd()
        try:
            os.chdir(tmp_path)
            result = main.check_env_file()
            assert result is True
        finally:
            os.chdir(original_dir)
    
    def test_check_env_file_not_exists(self, tmp_path, capsys):
        """测试.env文件不存在时的检查"""
        # 切换到临时目录（没有.env文件）
        original_dir = os.getcwd()
        try:
            os.chdir(tmp_path)
            result = main.check_env_file()
            assert result is False
            
            # 检查输出信息
            captured = capsys.readouterr()
            assert "未找到 .env 配置文件" in captured.out
            assert ".env.example" in captured.out
        finally:
            os.chdir(original_dir)
    
    def test_print_banner(self, capsys):
        """测试横幅打印功能"""
        main.print_banner()
        captured = capsys.readouterr()
        
        assert "聊天记录AI数据集生成系统" in captured.out
        assert "Chat Records AI Dataset Generator" in captured.out
        assert "Version: 1.0.0" in captured.out
    
    @patch('main.setup_windows_encoding')
    @patch('main.print_banner')
    @patch('main.check_env_file')
    @patch('main.ConfigManager')
    @patch('main.DatasetPipeline')
    @patch('main.LogManager')
    def test_main_success_flow(self, mock_logger_class, mock_pipeline, mock_config_class, 
                               mock_check_env, mock_print_banner, mock_setup_encoding):
        """测试主函数成功流程"""
        # 模拟.env文件存在
        mock_check_env.return_value = True
        
        # 模拟日志管理器
        mock_logger = MagicMock()
        mock_logger_class.return_value = mock_logger
        
        # 模拟配置管理器
        mock_config = MagicMock()
        mock_config.validate.return_value = True
        mock_config.output_file = "test_output.json"
        mock_config_class.return_value = mock_config
        
        # 模拟管道
        mock_pipeline_instance = MagicMock()
        mock_pipeline_instance.stats = {
            'total_files': 1,
            'loaded_files': 1,
            'total_messages': 10,
            'valid_messages': 8,
            'topic_groups': 2,
            'extracted_pairs': 5,
            'ai_processed_pairs': 5,
            'quality_enhanced_pairs': 5,
            'final_pairs': 5,
            'output_file': 'test_output.json'
        }
        mock_pipeline.return_value = mock_pipeline_instance
        
        # 运行主函数（成功情况下不会调用sys.exit）
        main.main()
        
        # 验证调用
        mock_setup_encoding.assert_called_once()
        mock_print_banner.assert_called_once()
        mock_check_env.assert_called_once()
        mock_config.load_from_env.assert_called_once()
        mock_config.validate.assert_called_once()
        mock_pipeline_instance.run.assert_called_once()
    
    @patch('main.setup_windows_encoding')
    @patch('main.print_banner')
    @patch('main.check_env_file')
    def test_main_no_env_file(self, mock_check_env, mock_print_banner, mock_setup_encoding):
        """测试.env文件不存在时的主函数行为"""
        mock_check_env.return_value = False
        
        with pytest.raises(SystemExit) as exc_info:
            main.main()
        
        assert exc_info.value.code == 1
    
    @patch('main.setup_windows_encoding')
    @patch('main.print_banner')
    @patch('main.check_env_file')
    @patch('main.ConfigManager')
    @patch('main.LogManager')
    def test_main_config_validation_fails(self, mock_logger_class, mock_config_class, 
                                          mock_check_env, mock_print_banner, mock_setup_encoding):
        """测试配置验证失败时的主函数行为"""
        mock_check_env.return_value = True
        
        # 模拟日志管理器
        mock_logger = MagicMock()
        mock_logger_class.return_value = mock_logger
        
        # 模拟配置验证失败
        mock_config = MagicMock()
        mock_config.validate.return_value = False
        mock_config_class.return_value = mock_config
        
        with pytest.raises(SystemExit) as exc_info:
            main.main()
        
        assert exc_info.value.code == 1
    
    @patch('main.setup_windows_encoding')
    @patch('main.print_banner')
    @patch('main.check_env_file')
    @patch('main.ConfigManager')
    @patch('main.DatasetPipeline')
    @patch('main.LogManager')
    def test_main_pipeline_exception(self, mock_logger_class, mock_pipeline, mock_config_class, 
                                     mock_check_env, mock_print_banner, mock_setup_encoding):
        """测试管道执行异常时的主函数行为"""
        mock_check_env.return_value = True
        
        # 模拟日志管理器
        mock_logger = MagicMock()
        mock_logger_class.return_value = mock_logger
        
        # 模拟配置管理器
        mock_config = MagicMock()
        mock_config.validate.return_value = True
        mock_config_class.return_value = mock_config
        
        # 模拟管道抛出异常
        mock_pipeline_instance = MagicMock()
        mock_pipeline_instance.run.side_effect = Exception("Test error")
        mock_pipeline.return_value = mock_pipeline_instance
        
        with pytest.raises(SystemExit) as exc_info:
            main.main()
        
        assert exc_info.value.code == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

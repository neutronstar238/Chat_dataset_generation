#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
聊天记录AI数据集生成系统 - 主程序

本程序将导出的JSON格式聊天记录转换为适用于Qwen3:14b模型微调的训练数据集。
通过消息的 is_send 字段（1=我发送，0=对方发送）自动区分对话双方。

使用方法:
    1. 复制 .env.example 为 .env
    2. 在 .env 文件中配置必需参数
    3. 运行: python main.py
"""

import sys
import os
import io

from src.config_manager import ConfigManager
from src.dataset_pipeline import DatasetPipeline
from src.log_manager import LogManager


def setup_windows_encoding():
    """设置Windows控制台UTF-8编码"""
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


def print_banner():
    """打印程序横幅"""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║     聊天记录AI数据集生成系统                              ║
║     Chat Records AI Dataset Generator                        ║
║                                                              ║
║     Version: 1.0.0                                           ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def check_env_file() -> bool:
    """
    检查.env文件是否存在
    
    Returns:
        bool: 如果.env文件存在返回True，否则返回False
    """
    if not os.path.exists('.env'):
        print("❌ 错误：未找到 .env 配置文件")
        print()
        print("请按照以下步骤配置：")
        print("  1. 复制 .env.example 为 .env")
        print("     命令: copy .env.example .env  (Windows)")
        print("     命令: cp .env.example .env    (Linux/Mac)")
        print()
        print("  2. 编辑 .env 文件，填写必需的配置项：")
        print("     - DATA_DIR: 聊天记录文件夹路径")
        print("     - OUTPUT_FILE: 输出文件路径")
        print("     - AI_API_KEY: AI服务API密钥")
        print("     - AI_API_ENDPOINT: AI服务端点")
        print("     - AI_MODEL: AI模型名称")
        print()
        return False
    return True


def main():
    """主函数"""
    # 设置Windows编码
    setup_windows_encoding()
    
    # 打印横幅
    print_banner()
    
    # 创建日志管理器
    logger = LogManager()
    
    try:
        # 检查.env文件
        if not check_env_file():
            sys.exit(1)
        
        logger.info("正在加载配置...")
        
        # 加载配置
        config = ConfigManager()
        config.load_from_env()
        
        logger.success("配置加载完成")
        
        # 验证配置
        logger.info("正在验证配置...")
        if not config.validate():
            logger.error("配置验证失败，请检查 .env 文件中的配置项")
            print()
            print("提示：请确保以下配置项已正确填写：")
            print("  - DATA_DIR: 聊天记录文件夹路径")
            print("  - OUTPUT_FILE: 输出文件路径")
            print("  - AI_API_KEY: AI服务API密钥")
            print("  - AI_API_ENDPOINT: AI服务端点")
            print("  - AI_MODEL: AI模型名称")
            print()
            sys.exit(1)
        
        logger.success("配置验证通过")
        print()
        
        # 运行数据集生成流程
        pipeline = DatasetPipeline(config)
        pipeline.run()
        
        # 输出完成信息和详细统计
        print()
        logger.success("🎉 所有任务完成！")
        print()
        
        # 显示详细统计摘要
        stats = pipeline.stats
        print("=" * 70)
        print("📊 最终统计摘要")
        print("=" * 70)
        print()
        print(f"📂 文件处理:")
        print(f"   • 扫描文件数: {stats['total_files']}")
        print(f"   • 成功加载: {stats['loaded_files']}")
        print()
        print(f"💬 消息处理:")
        print(f"   • 总消息数: {stats['total_messages']}")
        print(f"   • 有效消息数: {stats['valid_messages']}")
        if stats['total_messages'] > 0:
            filter_rate = (stats['valid_messages'] / stats['total_messages'] * 100)
            print(f"   • 过滤率: {filter_rate:.1f}%")
        print()
        print(f"🎯 主题分组:")
        print(f"   • 主题组数量: {stats['topic_groups']}")
        if stats['topic_groups'] > 0:
            avg_messages = stats['valid_messages'] / stats['topic_groups']
            print(f"   • 平均每组消息数: {avg_messages:.1f}")
        print()
        print(f"🤖 AI分析:")
        print(f"   • 提炼的训练数据: {stats['extracted_pairs']}")
        if stats['topic_groups'] > 0:
            avg_pairs = stats['extracted_pairs'] / stats['topic_groups']
            print(f"   • 平均每主题提炼: {avg_pairs:.1f} 条")
        print()
        print(f"✨ 质量增强:")
        print(f"   • 增强前: {stats['ai_processed_pairs']}")
        print(f"   • 增强后: {stats['quality_enhanced_pairs']}")
        if stats['ai_processed_pairs'] > 0:
            retention_rate = (stats['quality_enhanced_pairs'] / stats['ai_processed_pairs'] * 100)
            print(f"   • 保留率: {retention_rate:.1f}%")
        print()
        print(f"💾 最终输出:")
        print(f"   • 训练数据条数: {stats['final_pairs']}")
        print(f"   • 输出文件: {stats['output_file']}")
        print()
        print("=" * 70)
        print()
        
        logger.info("下一步：")
        print("  1. 检查生成的数据集文件")
        print("  2. 验证数据集格式和内容")
        print("  3. 使用数据集进行Qwen3:14b模型微调")
        print()
        
    except KeyboardInterrupt:
        print()
        logger.warning("用户中断操作")
        sys.exit(130)
        
    except Exception as e:
        logger.error("程序执行过程中发生错误", e)
        print()
        print("如果问题持续存在，请检查：")
        print("  1. .env 配置是否正确")
        print("  2. 聊天记录文件格式是否正确")
        print("  3. AI API 配置是否有效")
        print("  4. 网络连接是否正常")
        print()
        sys.exit(1)


if __name__ == "__main__":
    main()

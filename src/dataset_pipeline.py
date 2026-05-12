"""
数据集生成管道模块

本模块实现完整的数据处理流程，集成所有组件：
- 文件加载器 (FileLoader)
- 消息过滤器 (MessageFilter)
- 主题分组器 (TopicGrouper) - 新架构
- AI主题分析器 (AITopicAnalyzer) - 新架构
- 数据质量增强器 (DataQualityEnhancer)
- 数据集生成器 (DatasetGenerator)
- 日志管理器 (LogManager)
"""

from typing import Optional
from src.config_manager import ConfigManager
from src.file_loader import FileLoader
from src.message_filter import MessageFilter
from src.topic_grouper import TopicGrouper
from src.ai_topic_analyzer import AITopicAnalyzer
from src.data_quality import DataQualityEnhancer
from src.dataset_generator import DatasetGenerator
from src.log_manager import LogManager
from src.data_models import ChatRecord, DialoguePair, TopicGroup, Message


class DatasetPipeline:
    """
    数据集生成管道类
    
    集成所有组件，实现从聊天记录文件到训练数据集的完整转换流程。
    提供进度显示和统计信息输出。
    """
    
    def __init__(self, config: ConfigManager):
        """
        初始化数据集生成管道
        
        Args:
            config: 配置管理器实例
        """
        self.config = config
        self.logger = LogManager()
        
        # 初始化各个组件
        self.file_loader = FileLoader(config.data_dir)
        self.message_filter = MessageFilter(
            enable_emoji_cleaning=config.enable_emoji_cleaning,
            min_message_length=config.min_message_length
        )
        # 新架构：使用TopicGrouper代替DialogueExtractor
        self.topic_grouper = TopicGrouper(
            time_gap_threshold=config.time_gap_threshold,
            min_messages=config.min_messages_per_topic
        )
        # 新架构：使用AITopicAnalyzer替换AIProcessor
        self.ai_topic_analyzer = AITopicAnalyzer(
            api_key=config.ai_api_key,
            endpoint=config.ai_api_endpoint,
            model=config.ai_model,
            max_retries=config.max_retries,
        )
        self.quality_enhancer = DataQualityEnhancer(
            min_length=config.min_message_length,
            enable_deduplication=config.enable_deduplication,
            enable_desensitization=config.enable_desensitization,
            enable_multi_turn_merge=False  # 默认不启用多轮合并
        )
        self.dataset_generator = DatasetGenerator(config.output_file)
        
        # 统计信息
        self.stats = {
            'total_files': 0,
            'loaded_files': 0,
            'total_messages': 0,
            'valid_messages': 0,
            'topic_groups': 0,  # 新增：主题组数量
            'extracted_pairs': 0,  # 从主题提炼的数据条数
            'ai_processed_pairs': 0,
            'quality_enhanced_pairs': 0,
            'final_pairs': 0,
            'output_file': config.output_file
        }
    
    def run(self) -> None:
        """
        运行完整的数据集生成流程
        
        流程步骤：
        0. API连通性测试
        1. 加载聊天记录文件
        2. 过滤消息
        3. 提取对话对
        4. AI处理优化
        5. 数据质量增强
        6. 生成并保存数据集
        7. 输出统计摘要
        """
        try:
            self.logger.section("聊天记录AI数据集生成系统")
            
            # 显示配置信息
            self._display_config()
            
            # 步骤0: API连通性测试
            if not self._test_api_connectivity():
                self.logger.error("API连通性测试失败，流程终止")
                self.logger.info("请检查以下配置项：")
                self.logger.info("  - AI_API_KEY: API密钥是否正确")
                self.logger.info("  - AI_API_ENDPOINT: API端点是否正确")
                self.logger.info("  - AI_MODEL: 模型名称是否正确")
                self.logger.info("  - 网络连接是否正常")
                return
            
            # 步骤1: 加载聊天记录文件
            chat_records = self._load_chat_records()
            if not chat_records:
                self.logger.error("没有成功加载任何聊天记录文件，流程终止")
                return
            
            # 步骤2: 过滤消息
            all_valid_messages = self._filter_messages(chat_records)
            if not all_valid_messages:
                self.logger.error("没有找到有效的文本消息，流程终止")
                return
            
            # 步骤3: 提取对话对
            dialogue_pairs = self._extract_dialogue_pairs(all_valid_messages)
            if not dialogue_pairs:
                self.logger.error("没有提取到有效的对话对，流程终止")
                self.logger.info("提示：请检查聊天记录是否包含足够的连续文本消息")
                return
            
            # 步骤4: AI处理优化
            processed_pairs = self._process_with_ai(dialogue_pairs)
            
            # 步骤5: 数据质量增强
            enhanced_pairs = self._enhance_quality(processed_pairs)
            if not enhanced_pairs:
                self.logger.warning("质量增强后没有剩余对话对，流程终止")
                return
            
            # 步骤6: 生成并保存数据集
            self._generate_dataset(enhanced_pairs)
            
            # 步骤7: 输出统计摘要
            self._display_summary()
            
            self.logger.success("数据集生成完成！")
            
        except KeyboardInterrupt:
            self.logger.warning("\n用户中断操作")
        except Exception as e:
            self.logger.error(f"数据集生成过程中发生错误", e)
            raise
    
    def _display_config(self) -> None:
        """显示配置信息"""
        self.logger.section("配置信息")
        config_summary = self.config.get_summary()
        
        print(f"📂 数据目录: {config_summary['data_dir']}")
        print(f"💾 输出文件: {config_summary['output_file']}")
        print(f"🤖 AI模型: {config_summary['ai_model']}")
        print(f"🔄 最大重试次数: {config_summary['max_retries']}")
        print(f"⚡ 并发请求数: {config_summary['concurrent_requests']}")
        print(f"🧹 表情清理: {'启用' if config_summary['enable_emoji_cleaning'] else '禁用'}")
        print(f"🔍 对话去重: {'启用' if config_summary['enable_deduplication'] else '禁用'}")
        print(f"🛡️ 隐私脱敏: {'启用' if config_summary['enable_desensitization'] else '禁用'}")
        print(f"📏 最小消息长度: {config_summary['min_message_length']} 字符")
        print()
    
    def _test_api_connectivity(self) -> bool:
        """
        测试API连通性
        
        在管道运行前，使用一个简单的测试主题验证API连通性。
        测试主题包含2-3条简单消息，验证API能够返回有效响应。
        
        Returns:
            bool: API连通性测试是否通过
        """
        self.logger.section("步骤 0/6: API连通性测试")
        
        self.logger.info("正在测试AI API连通性...")
        
        # 创建一个简单的测试主题
        from datetime import datetime
        test_messages = [
            Message(
                local_id=1,
                create_time=int(datetime.now().timestamp()),
                formatted_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                type="text",
                local_type=1,
                content="你好",
                is_send=0,
                sender_display_name="对方",
            ),
            Message(
                local_id=2,
                create_time=int(datetime.now().timestamp()) + 1,
                formatted_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                type="text",
                local_type=1,
                content="在吗",
                is_send=0,
                sender_display_name="对方",
            ),
            Message(
                local_id=3,
                create_time=int(datetime.now().timestamp()) + 2,
                formatted_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                type="text",
                local_type=1,
                content="在的",
                is_send=1,
                sender_display_name="我",
            )
        ]
        
        test_topic = TopicGroup(
            topic_id="test_connectivity",
            messages=test_messages,
            start_time=int(datetime.now().timestamp()),
            end_time=int(datetime.now().timestamp()) + 2,
            message_count=3,
            formatted_start_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            formatted_end_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        
        try:
            # 调用AI分析器测试API
            result = self.ai_topic_analyzer.analyze_topic(test_topic)
            
            # 检查是否返回有效响应
            if result is not None and isinstance(result, list):
                self.logger.success("✅ API连通性测试通过")
                if len(result) > 0:
                    self.logger.info(f"   测试返回了 {len(result)} 条数据")
                else:
                    self.logger.info("   API响应正常（未提炼出数据，这是正常的）")
                return True
            else:
                self.logger.error("❌ API连通性测试失败：返回格式不正确")
                return False
                
        except Exception as e:
            self.logger.error(f"❌ API连通性测试失败：{str(e)}")
            return False
    
    def _load_chat_records(self) -> list[ChatRecord]:
        """
        加载聊天记录文件
        
        Returns:
            list[ChatRecord]: 加载的聊天记录列表
        """
        self.logger.section("步骤 1/6: 加载聊天记录文件")
        
        try:
            # 扫描文件
            json_files = self.file_loader.scan_files()
            self.stats['total_files'] = len(json_files)
            
            if not json_files:
                self.logger.warning(f"在目录 {self.config.data_dir} 中没有找到JSON文件")
                return []
            
            self.logger.info(f"找到 {len(json_files)} 个JSON文件")
            
            # 加载所有文件
            chat_records = []
            for i, file_path in enumerate(json_files, 1):
                self.logger.progress(i, len(json_files), "加载文件")
                
                chat_record = self.file_loader.load_file(file_path)
                if chat_record:
                    chat_records.append(chat_record)
                    self.stats['total_messages'] += len(chat_record.messages)
            
            self.stats['loaded_files'] = len(chat_records)
            
            self.logger.success(f"成功加载 {len(chat_records)}/{len(json_files)} 个文件")
            self.logger.info(f"总消息数: {self.stats['total_messages']}")
            
            return chat_records
            
        except Exception as e:
            self.logger.error("加载聊天记录文件时发生错误", e)
            raise
    
    def _filter_messages(self, chat_records: list[ChatRecord]) -> list:
        """
        过滤消息，只保留有效的文本消息
        
        Args:
            chat_records: 聊天记录列表
            
        Returns:
            list: 所有有效消息的列表
        """
        self.logger.section("步骤 2/6: 过滤消息")
        
        all_valid_messages = []
        
        for i, record in enumerate(chat_records, 1):
            self.logger.progress(i, len(chat_records), "过滤消息")
            
            # 过滤消息
            valid_messages = self.message_filter.filter_messages(record.messages)
            all_valid_messages.extend(valid_messages)
        
        self.stats['valid_messages'] = len(all_valid_messages)
        
        filter_rate = (self.stats['valid_messages'] / self.stats['total_messages'] * 100) if self.stats['total_messages'] > 0 else 0
        
        self.logger.success(f"过滤完成: {self.stats['valid_messages']}/{self.stats['total_messages']} 条有效消息 ({filter_rate:.1f}%)")
        
        return all_valid_messages
    
    def _extract_dialogue_pairs(self, messages: list) -> list[DialoguePair]:
        """
        提取对话对（新架构：先分组主题，再由AI分析）
        
        Args:
            messages: 有效消息列表
            
        Returns:
            list[DialoguePair]: 提炼的对话对列表
        """
        self.logger.section("步骤 3/6: 主题分组与AI分析")
        
        self.logger.info("正在按时间分组消息...")
        
        # 按时间分组成主题
        topic_groups = self.topic_grouper.group_by_time(messages)
        
        self.stats['topic_groups'] = len(topic_groups)
        
        self.logger.success(f"分组完成: {len(topic_groups)} 个主题组")
        
        if not topic_groups:
            self.logger.warning("没有生成任何主题组")
            return []
        
        # 使用AI分析主题并提炼对话对
        self.logger.info(f"正在使用AI分析 {len(topic_groups)} 个主题...")
        self.logger.info(f"并发请求数: {self.config.concurrent_requests}")
        
        # 定义进度回调函数
        def progress_callback(completed, total):
            self.logger.progress(completed, total, "AI主题分析")
        
        try:
            # 批量分析主题（带进度显示）
            dialogue_pairs = self.ai_topic_analyzer.analyze_batch(
                topics=topic_groups,
                max_workers=self.config.concurrent_requests,
                progress_callback=progress_callback
            )
            
            self.stats['extracted_pairs'] = len(dialogue_pairs)
            
            self.logger.success(f"AI分析完成: 从 {len(topic_groups)} 个主题提炼出 {len(dialogue_pairs)} 条训练数据")
            
            return dialogue_pairs
            
        except Exception as e:
            self.logger.error("AI主题分析过程中发生错误", e)
            self.logger.warning("无法提炼对话对")
            return []
    
    def _process_with_ai(self, dialogue_pairs: list[DialoguePair]) -> list[DialoguePair]:
        """
        使用AI处理优化对话对（新架构中已在主题分析阶段完成）
        
        Args:
            dialogue_pairs: 原始对话对列表
            
        Returns:
            list[DialoguePair]: 对话对列表（新架构中直接返回，不再进行二次处理）
        """
        self.logger.section("步骤 4/6: AI处理优化")
        
        if not dialogue_pairs:
            return []
        
        # 新架构中，AI分析已在主题提炼阶段完成
        # 这里直接返回，不再进行二次AI处理
        self.logger.info(f"AI分析已在主题提炼阶段完成")
        self.logger.info(f"跳过二次AI处理，直接进入质量增强阶段")
        
        self.stats['ai_processed_pairs'] = len(dialogue_pairs)
        
        return dialogue_pairs
    
    def _enhance_quality(self, dialogue_pairs: list[DialoguePair]) -> list[DialoguePair]:
        """
        数据质量增强
        
        Args:
            dialogue_pairs: 对话对列表
            
        Returns:
            list[DialoguePair]: 增强后的对话对列表
        """
        self.logger.section("步骤 5/6: 数据质量增强")
        
        if not dialogue_pairs:
            return []
        
        self.logger.info(f"正在进行质量增强...")
        
        # 记录增强前的数量
        before_count = len(dialogue_pairs)
        
        # 执行质量增强
        enhanced_pairs = self.quality_enhancer.enhance(dialogue_pairs)
        
        self.stats['quality_enhanced_pairs'] = len(enhanced_pairs)
        self.stats['final_pairs'] = len(enhanced_pairs)
        
        # 计算过滤掉的数量
        filtered_count = before_count - len(enhanced_pairs)
        
        self.logger.success(f"质量增强完成: {len(enhanced_pairs)} 个对话对")
        
        if filtered_count > 0:
            self.logger.info(f"  - 过滤掉: {filtered_count} 个对话对")
            self.logger.info(f"    (短对话、重复对话等)")
        
        return enhanced_pairs
    
    def _generate_dataset(self, dialogue_pairs: list[DialoguePair]) -> None:
        """
        生成并保存数据集
        
        Args:
            dialogue_pairs: 最终的对话对列表
        """
        self.logger.section("步骤 6/6: 生成并保存数据集")
        
        if not dialogue_pairs:
            self.logger.warning("没有对话对可以保存")
            return
        
        # 准备元数据（不含个人信息）
        metadata = {
            'total_files_processed': self.stats['loaded_files'],
            'total_messages': self.stats['total_messages'],
            'valid_messages': self.stats['valid_messages'],
            'topic_groups': self.stats['topic_groups'],
            'extracted_pairs': self.stats['extracted_pairs'],
            'ai_processed': True,
            'quality_enhanced': True
        }
        
        self.logger.info(f"正在生成数据集...")
        
        # 生成并保存
        self.dataset_generator.generate(dialogue_pairs, metadata)
        
        self.logger.success("数据集生成完成")
    
    def _display_summary(self) -> None:
        """显示统计摘要"""
        self.logger.summary(self.stats)

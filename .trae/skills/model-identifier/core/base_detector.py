"""
检测器基类
所有具体模型系列的检测器都需要继承此类并实现 detect 方法
"""
from abc import ABC, abstractmethod
from typing import List

from utils.types import (
    ModelIdentificationResult,
    ConversationContext,
)


class BaseDetector(ABC):
    """模型检测器抽象基类"""

    # 子类需定义：所属模型系列名称
    family_name: str = ""
    # 子类需定义：厂商/组织名称
    vendor_name: str = ""

    def __init__(self):
        # 子检测器自定义配置
        self.config = {}

    @abstractmethod
    def detect_by_keyword(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        基于关键词的快速检测
        :param context: 对话上下文
        :return: 识别结果（confidence=0 表示未命中）
        """
        raise NotImplementedError

    @abstractmethod
    def detect_by_feature(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        基于对话特征的深度检测
        :param context: 对话上下文
        :return: 识别结果（confidence=0 表示未命中）
        """
        raise NotImplementedError

    def detect(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        混合检测入口（关键词 + 特征），默认取置信度较高的结果
        子类可根据需要重写此方法实现更复杂的融合策略
        """
        kw_result = self.detect_by_keyword(context)
        ft_result = self.detect_by_feature(context)

        # 取置信度较高的结果，证据合并
        if kw_result.confidence >= ft_result.confidence:
            result = kw_result
            if ft_result.confidence > 0:
                result.evidence.extend(ft_result.evidence)
                result.method = "hybrid"
        else:
            result = ft_result
            if kw_result.confidence > 0:
                result.evidence.extend(kw_result.evidence)
                result.method = "hybrid"

        return result

    def _empty_result(self) -> ModelIdentificationResult:
        """返回空的、未命中的识别结果（辅助方法）"""
        from utils.types import ModelFamily, DetectionMethod
        return ModelIdentificationResult(
            model_family=ModelFamily.UNKNOWN,
            model_vendor=self.vendor_name,
            model_name="",
            model_version=None,
            confidence=0.0,
            evidence=[],
            method=DetectionMethod.KEYWORD,
        )

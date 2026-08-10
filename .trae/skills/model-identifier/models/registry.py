"""
模型检测器注册表
集中管理所有系列的检测器，负责注册、查询、调度
"""
from typing import Dict, List, Type

from core.base_detector import BaseDetector
from models.openai import OpenAIDetector
from models.anthropic import ClaudeDetector
from models.chinese import ChineseLLMDetector
from models.opensource import OpenSourceDetector
from utils.types import ModelFamily


class DetectorRegistry:
    """检测器注册表"""

    def __init__(self):
        # { family_name: detector_instance }
        self._detectors: Dict[str, BaseDetector] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        """注册默认内置的四个系列检测器"""
        self.register(ModelFamily.OPENAI.value, OpenAIDetector())
        self.register(ModelFamily.ANTHROPIC.value, ClaudeDetector())
        self.register(ModelFamily.CHINESE.value, ChineseLLMDetector())
        self.register(ModelFamily.OPENSOURCE.value, OpenSourceDetector())

    # ---------- 对外接口 ----------
    def register(self, family: str, detector: BaseDetector) -> None:
        """
        注册一个检测器（支持后续扩展新系列）
        :param family: 模型系列名称（唯一键）
        :param detector: 检测器实例
        """
        self._detectors[family] = detector

    def unregister(self, family: str) -> None:
        """移除一个检测器"""
        self._detectors.pop(family, None)

    def get(self, family: str) -> BaseDetector | None:
        """按系列名获取检测器"""
        return self._detectors.get(family)

    def list_families(self) -> List[str]:
        """列出当前已注册的所有模型系列"""
        return list(self._detectors.keys())

    def all_detectors(self) -> List[BaseDetector]:
        """获取全部检测器实例列表（用于全系列识别）"""
        return list(self._detectors.values())


# 全局单例（方便主入口直接使用）
global_registry = DetectorRegistry()

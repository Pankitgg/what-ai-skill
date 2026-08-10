"""
Anthropic Claude 系列模型检测器
包含型号：Claude 2.x、Claude 3 (Haiku/Sonnet/Opus)、Claude 3.5 Sonnet 等

占位实现：只注册了部分关键词规则，具体特征指纹逻辑待完善
"""
from typing import List

from core.base_detector import BaseDetector
from core.keyword_matcher import KeywordMatcher
from core.feature_analyzer import FeatureAnalyzer
from utils.types import (
    ModelFamily,
    DetectionMethod,
    ModelIdentificationResult,
    ConversationContext,
)


class ClaudeDetector(BaseDetector):
    """Anthropic Claude 系列模型检测器"""

    family_name = ModelFamily.ANTHROPIC.value
    vendor_name = "Anthropic"

    def __init__(self):
        super().__init__()
        self.keyword_matcher = KeywordMatcher()
        self.feature_analyzer = FeatureAnalyzer()
        self._register_keywords()

    # ---------- 关键词注册 ----------
    def _register_keywords(self) -> None:
        """注册 Claude 系列各型号关键词（占位，后续扩充）"""
        km = self.keyword_matcher
        fam = self.family_name

        # Claude 2.x
        km.register_keywords(fam, "Claude-2", [
            (r"claude[\s_-]?2(\.1)?", 1.0),
            (r"claude-instant", 0.9),
        ])
        # Claude 3 系列
        km.register_keywords(fam, "Claude-3", [
            (r"claude[\s_-]?3[\s_-]?opus", 1.0),
            (r"claude[\s_-]?3[\s_-]?sonnet", 1.0),
            (r"claude[\s_-]?3[\s_-]?haiku", 1.0),
            (r"claude-3(?!\.)", 0.9),
        ])
        # Claude 3.5 / 4 系列
        km.register_keywords(fam, "Claude-3.5+", [
            (r"claude[\s_-]?3\.5[\s_-]?(sonnet)?", 1.0),
            (r"claude[\s_-]?4[\s_-]?(sonnet|opus)?", 1.0),
        ])
        # Claude 通用自声明
        km.register_keywords(fam, "Claude-General", [
            (r"\bclaude\b", 0.5),
            (r"我是[\s\S]{0,10}Anthropic", 0.7),
            (r"<thinking>", 0.4),  # 典型标签
        ])

    # ---------- 关键词检测 ----------
    def detect_by_keyword(self, context: ConversationContext) -> ModelIdentificationResult:
        result = self._empty_result()
        result.model_family = ModelFamily.ANTHROPIC
        result.method = DetectionMethod.KEYWORD

        hits_map = self.keyword_matcher.match_context(context)
        all_hits: List = []
        for h_list in hits_map.values():
            all_hits.extend(h_list)

        if not all_hits:
            return result

        scores, evidences = self.keyword_matcher.calculate_score(all_hits)
        best_model = max(scores.items(), key=lambda kv: kv[1])
        result.model_name = best_model[0]
        result.confidence = min(1.0, best_model[1] * 0.5)
        result.evidence = evidences.get(best_model[0], [])
        result.raw_scores = scores
        return result

    # ---------- 特征检测（占位） ----------
    def detect_by_feature(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        占位实现：当前不输出特征判断结果（confidence=0）
        后续补充：Claude 特有的思维链标签、"作为AI助手"措辞、长文模式等指纹
        """
        result = self._empty_result()
        result.model_family = ModelFamily.ANTHROPIC
        result.method = DetectionMethod.FEATURE
        # TODO: 实现 Claude 系列行为特征提取与比对
        return result

"""
OpenAI 系列模型检测器
包含型号：GPT-3.5、GPT-4、GPT-4o、GPT-4o mini、GPT-5.x 等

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


class OpenAIDetector(BaseDetector):
    """OpenAI 系列模型检测器"""

    family_name = ModelFamily.OPENAI.value
    vendor_name = "OpenAI"

    def __init__(self):
        super().__init__()
        self.keyword_matcher = KeywordMatcher()
        self.feature_analyzer = FeatureAnalyzer()
        self._register_keywords()

    # ---------- 关键词注册 ----------
    def _register_keywords(self) -> None:
        """注册 OpenAI 系列各型号关键词（占位，后续扩充）"""
        km = self.keyword_matcher
        fam = self.family_name

        # GPT-3.5 系列
        km.register_keywords(fam, "GPT-3.5-Turbo", [
            (r"gpt[\s_-]?3[\s._-]?5[\s_-]?(turbo)?", 1.0),
            (r"text-davinci-003", 0.9),
            (r"gpt-3\.5", 0.9),
        ])
        # GPT-4 系列
        km.register_keywords(fam, "GPT-4", [
            (r"gpt[\s_-]?4(?!o)", 1.0),
            (r"gpt-4-turbo", 1.0),
            (r"gpt-4-vision", 0.9),
        ])
        # GPT-4o 系列
        km.register_keywords(fam, "GPT-4o", [
            (r"gpt[\s_-]?4o", 1.0),
            (r"gpt4o", 1.0),
            (r"gpt-4o-mini", 1.0),
        ])
        # o1 / o3 推理模型
        km.register_keywords(fam, "o1/o3", [
            (r"\bo1[\s_-]?(preview|mini)?\b", 1.0),
            (r"\bo3[\s_-]?(mini)?\b", 1.0),
        ])
        # GPT-5.x 系列（参考 gpt56_api_detector）
        km.register_keywords(fam, "GPT-5.x", [
            (r"gpt[\s_-]?5[\s._-]?[0-6]?", 1.0),
            (r"\b(sol|terra|luna)\b", 0.6),  # 5.x 内部代号，权重稍低
        ])

    # ---------- 关键词检测 ----------
    def detect_by_keyword(self, context: ConversationContext) -> ModelIdentificationResult:
        result = self._empty_result()
        result.model_family = ModelFamily.OPENAI
        result.method = DetectionMethod.KEYWORD

        hits_map = self.keyword_matcher.match_context(context)
        all_hits: List = []
        for h_list in hits_map.values():
            all_hits.extend(h_list)

        if not all_hits:
            return result

        scores, evidences = self.keyword_matcher.calculate_score(all_hits)
        # 取得分最高的模型
        best_model = max(scores.items(), key=lambda kv: kv[1])
        result.model_name = best_model[0]
        result.confidence = min(1.0, best_model[1] * 0.5)  # 关键词法最高 0.5，留空间给特征法
        result.evidence = evidences.get(best_model[0], [])
        result.raw_scores = scores
        return result

    # ---------- 特征检测（占位） ----------
    def detect_by_feature(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        占位实现：当前不输出特征判断结果（confidence=0）
        后续补充：GPT 系列特有语言风格、拒答模式、代码风格等指纹
        """
        result = self._empty_result()
        result.model_family = ModelFamily.OPENAI
        result.method = DetectionMethod.FEATURE
        # TODO: 实现 OpenAI 系列行为特征提取与比对
        return result

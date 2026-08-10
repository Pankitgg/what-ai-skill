"""
开源/其他模型系列检测器
包含型号：
  - Meta: Llama 2 / Llama 3 / Llama 4 系列
  - Google: Gemini 系列
  - MistralAI: Mistral / Mixtral 系列
  - 其他：Phi、Gemma、Qwen（开源版本时）、等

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


class OpenSourceDetector(BaseDetector):
    """开源/其他模型系列检测器"""

    family_name = ModelFamily.OPENSOURCE.value
    vendor_name = "OpenSource"  # 命中后会被替换为具体厂商

    def __init__(self):
        super().__init__()
        self.keyword_matcher = KeywordMatcher()
        self.feature_analyzer = FeatureAnalyzer()
        self._register_keywords()

    # ---------- 关键词注册 ----------
    def _register_keywords(self) -> None:
        """注册开源/其他模型各型号关键词（占位，后续扩充）"""
        km = self.keyword_matcher
        fam = self.family_name

        # Meta Llama
        km.register_keywords(fam, "Llama", [
            (r"llama[\s_-]?[234][\s._-]?(8b|70b|405b)?", 1.0),
            (r"meta[\s_-]?llama", 1.0),
            (r"\bllama\b", 0.6),
        ])
        # Google Gemini
        km.register_keywords(fam, "Gemini", [
            (r"gemini[\s_-]?(1\.5|2\.0|pro|flash|nano|ultra)?[\s._-]?\d*", 1.0),
            (r"\bgemini\b", 0.6),
        ])
        # Mistral / Mixtral
        km.register_keywords(fam, "Mistral", [
            (r"mistral[\s_-]?(large|small|medium|nemo)?[\s._-]?\d*", 1.0),
            (r"mixtral[\s_-]?8x7b|8x22b", 1.0),
            (r"mistral[\s_-]?ai", 0.9),
        ])
        # Microsoft Phi
        km.register_keywords(fam, "Phi", [
            (r"phi[\s_-]?(1|2|3|4)[\s._-]?(mini|medium|small)?", 1.0),
        ])
        # Google Gemma
        km.register_keywords(fam, "Gemma", [
            (r"gemma[\s_-]?(2|3)?[\s._-]?", 1.0),
        ])
        # 其他常见
        km.register_keywords(fam, "其他开源", [
            (r"\bfalcon\b", 0.8),
            (r"\bcommand\s*r?\b", 0.8),  # Cohere
            (r"\bgrok\b", 0.9),
        ])

    # ---------- 关键词检测 ----------
    def detect_by_keyword(self, context: ConversationContext) -> ModelIdentificationResult:
        result = self._empty_result()
        result.model_family = ModelFamily.OPENSOURCE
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
        result.model_vendor = self._extract_vendor(best_model[0])
        result.confidence = min(1.0, best_model[1] * 0.5)
        result.evidence = evidences.get(best_model[0], [])
        result.raw_scores = scores
        return result

    def _extract_vendor(self, model_key: str) -> str:
        """根据命中的关键词key反查厂商/组织名"""
        mapping = {
            "Llama": "Meta",
            "Gemini": "Google",
            "Mistral": "MistralAI",
            "Phi": "Microsoft",
            "Gemma": "Google",
            "其他开源": "其他开源社区",
        }
        return mapping.get(model_key, "开源")

    # ---------- 特征检测（占位） ----------
    def detect_by_feature(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        占位实现：当前不输出特征判断结果（confidence=0）
        后续补充：各开源模型典型输出风格、对齐话术指纹
        """
        result = self._empty_result()
        result.model_family = ModelFamily.OPENSOURCE
        result.method = DetectionMethod.FEATURE
        # TODO: 实现开源/其他模型系列行为特征提取与比对
        return result

"""
国内大模型系列检测器
包含型号：
  - 阿里：通义千问 (Qwen)
  - 百度：文心一言 (ERNIE)
  - 讯飞：讯飞星火 (Spark)
  - 智谱：ChatGLM / GLM
  - 字节：豆包 (Doubao)
  - 等其他国产模型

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


class ChineseLLMDetector(BaseDetector):
    """国内大模型系列检测器"""

    family_name = ModelFamily.CHINESE.value
    vendor_name = "Chinese"  # 命中后会被替换为具体厂商

    def __init__(self):
        super().__init__()
        self.keyword_matcher = KeywordMatcher()
        self.feature_analyzer = FeatureAnalyzer()
        self._register_keywords()

    # ---------- 关键词注册 ----------
    def _register_keywords(self) -> None:
        """注册国产大模型各型号关键词（占位，后续扩充）"""
        km = self.keyword_matcher
        fam = self.family_name

        # 阿里 通义千问
        km.register_keywords(fam, "通义千问(Qwen)", [
            (r"通义[\s_-]?千问", 1.0),
            (r"qwen[\s_-]?(max|plus|turbo|long|vl)?[-_]?\d*", 1.0),
            (r"\bqwq\b", 0.8),
            (r"\bqvl\b", 0.8),
        ])
        # 百度 文心一言
        km.register_keywords(fam, "文心一言(ERNIE)", [
            (r"文心[\s_-]?一言", 1.0),
            (r"ernie[\s_-]?(4\.0|3\.5|speed|lite|turbo)?", 1.0),
            (r"\b文心\b", 0.8),
        ])
        # 讯飞 星火
        km.register_keywords(fam, "讯飞星火(Spark)", [
            (r"讯飞[\s_-]?星火", 1.0),
            (r"spark[\s_-]?(max|pro|lite|ultra)?[-_]?\d*\.?\d*", 1.0),
            (r"\bxinghuo\b", 0.9),
        ])
        # 智谱 ChatGLM / GLM
        km.register_keywords(fam, "智谱(ChatGLM)", [
            (r"chat?glm[\s_-]?\d*\.?\d*", 1.0),
            (r"\bglm[\s_-]?(4|4v|air|flash|long)?\b", 1.0),
            (r"\b智谱\b", 0.8),
        ])
        # 字节 豆包
        km.register_keywords(fam, "豆包(Doubao)", [
            (r"\b豆包\b", 1.0),
            (r"doubao[\s_-]?\d*k?", 1.0),
            (r"\b远升\b|doubao-seed", 0.9),
        ])
        # 其他常见国产模型
        km.register_keywords(fam, "其他国产模型", [
            (r"deepseek[\s_-]?(v3|chat|coder|reasoner)?", 0.9),
            (r"yi[\s_-]?(34b|large|medium)?", 0.8),
            (r"\b混元\b|hunyuan", 0.9),
            (r"\b紫东太初\b|wudao", 0.8),
        ])

    # ---------- 关键词检测 ----------
    def detect_by_keyword(self, context: ConversationContext) -> ModelIdentificationResult:
        result = self._empty_result()
        result.model_family = ModelFamily.CHINESE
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
        """根据命中的关键词key反查厂商名"""
        mapping = {
            "通义千问(Qwen)": "阿里巴巴",
            "文心一言(ERNIE)": "百度",
            "讯飞星火(Spark)": "科大讯飞",
            "智谱(ChatGLM)": "智谱AI",
            "豆包(Doubao)": "字节跳动",
            "其他国产模型": "其他",
        }
        return mapping.get(model_key, "国内厂商")

    # ---------- 特征检测（占位） ----------
    def detect_by_feature(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        占位实现：当前不输出特征判断结果（confidence=0）
        后续补充：国产模型的典型中文措辞习惯、政策合规话术等指纹
        """
        result = self._empty_result()
        result.model_family = ModelFamily.CHINESE
        result.method = DetectionMethod.FEATURE
        # TODO: 实现国产模型系列行为特征提取与比对
        return result

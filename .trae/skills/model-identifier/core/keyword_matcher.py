"""
关键词匹配引擎
提供通用的关键词匹配能力，供各检测器调用
"""
import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class KeywordHit:
    """关键词命中信息"""
    keyword: str
    location: str          # 命中位置：user / assistant / system / metadata
    matched_text: str      # 实际匹配到的文本
    weight: float = 1.0    # 该关键词权重


class KeywordMatcher:
    """关键词匹配引擎"""

    def __init__(self):
        # 内部存储：{ 系列名: { 模型名: [ (关键词pattern, 权重) ... ] } }
        self._keyword_rules: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}

    def register_keywords(
        self,
        family: str,
        model_name: str,
        keywords: List[Tuple[str, float]]
    ) -> None:
        """
        注册关键词规则
        :param family: 模型系列
        :param model_name: 具体型号名
        :param keywords: [(正则表达式pattern, 权重), ...]
        """
        if family not in self._keyword_rules:
            self._keyword_rules[family] = {}
        if model_name not in self._keyword_rules[family]:
            self._keyword_rules[family][model_name] = []
        self._keyword_rules[family][model_name].extend(keywords)

    def match_text(
        self,
        text: str,
        location: str,
        family: Optional[str] = None,
    ) -> List[KeywordHit]:
        """
        对单段文本进行关键词匹配
        :param text: 待匹配文本
        :param location: 文本来源位置（用于记录）
        :param family: 可选，限定只在某个系列中匹配
        :return: 命中列表
        """
        hits: List[KeywordHit] = []
        if not text:
            return hits

        families = [family] if family else self._keyword_rules.keys()
        for fam in families:
            if fam not in self._keyword_rules:
                continue
            for model_name, rules in self._keyword_rules[fam].items():
                for pattern, weight in rules:
                    # 匹配时忽略大小写
                    for m in re.finditer(pattern, text, re.IGNORECASE):
                        hits.append(KeywordHit(
                            keyword=model_name,
                            location=location,
                            matched_text=m.group(0),
                            weight=weight,
                        ))
        return hits

    def match_context(self, context) -> Dict[str, List[KeywordHit]]:
        """
        对完整对话上下文执行匹配，按位置分组返回
        """
        results = {
            "system": [],
            "user": [],
            "assistant": [],
            "metadata": [],
        }
        # system prompt
        if getattr(context, "system_prompt", None):
            results["system"] = self.match_text(context.system_prompt, "system")
        # 对话轮次
        for turn in getattr(context, "turns", []):
            results["user"].extend(self.match_text(getattr(turn, "user_message", ""), "user"))
            results["assistant"].extend(self.match_text(getattr(turn, "assistant_message", ""), "assistant"))
        # metadata（例如接口返回的 model 字段）
        meta = getattr(context, "metadata", {}) or {}
        if meta:
            meta_text = " ".join(f"{k}:{v}" for k, v in meta.items() if isinstance(v, str))
            results["metadata"] = self.match_text(meta_text, "metadata")
        return results

    def calculate_score(
        self,
        hits: List[KeywordHit],
    ) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
        """
        根据命中列表计算各模型的得分与证据
        :return: ({模型名: 总得分}, {模型名: [证据列表]})
        """
        scores: Dict[str, float] = {}
        evidences: Dict[str, List[str]] = {}
        for hit in hits:
            key = hit.keyword
            scores[key] = scores.get(key, 0.0) + hit.weight
            ev = f"[{hit.location}] 匹配到关键词 '{hit.matched_text}'"
            evidences.setdefault(key, []).append(ev)
        return scores, evidences

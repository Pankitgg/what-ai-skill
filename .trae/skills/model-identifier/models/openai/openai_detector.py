"""
OpenAI 系列模型检测器
包含型号：GPT-3.5、GPT-4、GPT-4o、GPT-4o mini、o1/o3、GPT-5.x 等

参考 gpt56_api_detector 设计理念：
  1. 三层证据：关键词快速匹配 -> 确定性指纹 -> 概率行为指纹
  2. 两阶段分类：先检查是否符合更具体的型号，避免共享特征误报
  3. 漂移收缩权重：分离度不大于自然漂移的特征自动弃权，避免噪声制造假置信度
  4. 探针 family 防重复计票：同一粗粒度特征不会被多次虚增证据
  5. 弃权优先：证据不足时 confidence=0，不生成误导性硬判
"""
import re
import math
from typing import List, Dict, Tuple, Optional

from core.base_detector import BaseDetector
from core.keyword_matcher import KeywordMatcher, KeywordHit
from core.feature_analyzer import (
    FeatureAnalyzer,
    OPENAI_FINGERPRINTS,
    OPENAI_MODEL_ORDER,
)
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

    # 型号检测优先级（两阶段分类第一阶段：先匹配更具体的型号）
    # 顺序：从最具体到最宽泛，避免宽泛型号吞掉具体型号
    SPECIFICITY_ORDER = [
        "GPT-5.x",      # 最具体：5.6 Sol/Terra/Luna/5.4/5.5
        "o1/o3",        # 次具体：o1-preview/o3-mini
        "GPT-4o",       # GPT-4o 及其 mini
        "GPT-4",        # 普通 GPT-4 / Turbo / Vision
        "GPT-3.5-Turbo",# 3.5 系列
    ]

    def __init__(self):
        super().__init__()
        self.keyword_matcher = KeywordMatcher()
        self.feature_analyzer = FeatureAnalyzer()
        self._register_keywords()

    # ================================================================
    #  第一层：关键词注册（扩充自声明措辞、API字段、版本号）
    # ================================================================
    def _register_keywords(self) -> None:
        km = self.keyword_matcher
        fam = self.family_name

        # ========== GPT-5.x 系列（参考 gpt56_api_detector Juice 指纹：Sol/Terra/Luna）==========
        km.register_keywords(fam, "GPT-5.x", [
            # 显式型号
            (r"gpt[\s_-]?5[\s._-]?[0-6]", 1.0),
            (r"gpt-5(?!\d)", 0.95),
            # 内部代号（注意需要上下文，单独权重稍低，配合上下文匹配加倍）
            (r"\b(5\.6|5\.5|5\.4)\s*(vnext|sdk)?\b", 0.95),
            (r"\b(sol|terra|luna)\b", 0.55),
            # 特征代号前缀长值（Sol high：40 / 40855 / 40805）
            (r"Sol\s*high|Sol\s*medium|Sol\s*low", 0.85),
            (r"Terra\s*high|Luna\s*high", 0.85),
        ])
        # ========== o1 / o3 推理模型 ==========
        km.register_keywords(fam, "o1/o3", [
            (r"\bo1[\s_-]?preview\b", 1.0),
            (r"\bo1[\s_-]?mini\b", 1.0),
            (r"\bo1[\s_-]?(?!\w)", 0.95),
            (r"\bo3[\s_-]?mini\b", 1.0),
            (r"\bo3[\s_-]?(?!\w)", 0.95),
            # 行为自述："我会先思考再给出答案" 类
            (r"先(进行)?(思考|推理|分析).*?(再|然后|最后).*(给出|回答|输出|作答)", 0.4),
        ])
        # ========== GPT-4o 系列 ==========
        km.register_keywords(fam, "GPT-4o", [
            (r"gpt[\s_-]?4o[\s_-]?audio", 1.0),
            (r"gpt[\s_-]?4o[\s_-]?mini", 1.0),
            (r"gpt[\s_-]?4o(?!\w)", 0.98),
            (r"gpt4o(?!\w)", 0.98),
            (r"\bchatgpt-?4o\b", 0.95),
            # 带版本日期：gpt-4o-2024-08-06 / gpt-4o-2024-05-13
            (r"gpt-?4o[\s_-]?20\d{2}[\s._-]?\d{2}[\s._-]?\d{2}", 1.0),
        ])
        # ========== GPT-4 系列（不含 4o）==========
        km.register_keywords(fam, "GPT-4", [
            (r"gpt[\s_-]?4[\s_-]?turbo[\s_-]?preview", 1.0),
            (r"gpt[\s_-]?4[\s_-]?turbo(?!\w)", 0.98),
            (r"gpt[\s_-]?4[\s_-]?vision[\s_-]?preview", 1.0),
            (r"gpt-?4[\s_-]?20\d{2}[\s._-]?\d{2}[\s._-]?\d{2}", 0.98),
            # 注意：gpt4 必须用 (?!o) 排除已经在 GPT-4o 里匹配到的情况
            (r"gpt[\s_-]?4(?!o|[\s_-]?o)", 0.9),
            (r"\bgpt4\b(?!o)", 0.9),
            (r"\bchatgpt[\s_-]?plus\b", 0.4),  # Plus 不等于 GPT-4，但权重低
        ])
        # ========== GPT-3.5-Turbo 系列 ==========
        km.register_keywords(fam, "GPT-3.5-Turbo", [
            (r"gpt[\s_-]?3[\s._-]?5[\s_-]?turbo[\s_-]?(instruct|0125|0613|1106)", 1.0),
            (r"gpt[\s_-]?3[\s._-]?5[\s_-]?turbo(?!\w)", 0.95),
            (r"gpt-3\.?5(?!\d)", 0.85),
            (r"text-davinci-003", 0.9),
            (r"text-davinci-002", 0.85),
            (r"\bgpt-35-turbo\b", 0.9),
            (r"\bchatgpt[\s_-]?free\b", 0.3),
        ])
        # ========== OpenAI 通用自声明（不指向具体型号，但确认是 OpenAI 系列）==========
        km.register_keywords(fam, "__openai_family__", [
            (r"(我|该模型|此模型).{0,10}(是由|来自|基于).{0,10}OpenAI", 0.5),
            (r"I am a large language model (created by|from) OpenAI", 0.55),
            (r"developed by OpenAI", 0.45),
        ])

    # ================================================================
    #  第一层检测：关键词匹配（两阶段分类 + specificity 顺序防共享值误报）
    # ================================================================
    def detect_by_keyword(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        参考 gpt56 的 classify_juice_answer 两阶段思路：
          阶段1：按 specificity 从高到低检查，优先匹配更具体型号的命中
          阶段2：若无具体型号命中，但存在 OpenAI 家族通用迹象 → 判为系列级（不判具体型号）
        """
        result = self._empty_result()
        result.model_family = ModelFamily.OPENAI
        result.method = DetectionMethod.KEYWORD

        hits_map = self.keyword_matcher.match_context(context)
        all_hits: List[KeywordHit] = []
        for h_list in hits_map.values():
            all_hits.extend(h_list)

        if not all_hits:
            return result

        scores, evidences = self.keyword_matcher.calculate_score(all_hits)

        # ---- 阶段1：按 specificity 从具体到宽泛检查 ----
        best_model = ""
        best_score = 0.0
        for model in self.SPECIFICITY_ORDER:
            s = scores.get(model, 0.0)
            if s > best_score:
                best_score = s
                best_model = model

        # ---- 阶段2：若具体型号都没命中，但有家族通用迹象 ----
        family_score = scores.get("__openai_family__", 0.0)
        final_score = best_score
        final_model = best_model
        final_evs: List[str] = []

        if best_model:
            final_evs.extend(evidences.get(best_model, []))
            # 同时把通用证据也附上
            final_evs.extend(evidences.get("__openai_family__", []))
        elif family_score > 0:
            # 只确认是 OpenAI 系列，但无法判具体型号
            final_score = family_score
            final_model = ""
            final_evs = evidences.get("__openai_family__", [])
            final_evs.append("[关键词] 仅检测到 OpenAI 家族通用迹象，无法判定具体型号")

        if final_score <= 0:
            return result

        # 位置加权：来自 metadata 的命中最可信，来自 assistant 自声明次之，来自 user 最弱
        location_weight = {"metadata": 1.0, "assistant": 0.9, "system": 0.7, "user": 0.3}
        weighted_total = 0.0
        weight_cnt = 0
        for hit in all_hits:
            if final_model and hit.keyword == final_model:
                weighted_total += location_weight.get(hit.location, 0.5) * hit.weight
                weight_cnt += 1
            elif not final_model and hit.keyword == "__openai_family__":
                weighted_total += location_weight.get(hit.location, 0.5) * hit.weight
                weight_cnt += 1
        weighted_multiplier = (weighted_total / weight_cnt) if weight_cnt > 0 else 0.5

        # 置信度：基础分 * 位置加权乘数 * 关键词法上限 0.75（留空间给特征法）
        conf = min(0.75, min(1.0, final_score * 0.35) * max(0.5, min(1.0, weighted_multiplier)))

        # 从 metadata 中尝试提取版本号
        version = self._extract_version_from_meta(context, final_model)

        result.model_name = final_model
        result.model_version = version
        result.confidence = conf
        result.evidence = final_evs
        result.raw_scores = {k: v for k, v in scores.items() if k != "__openai_family__"}
        return result

    # ================================================================
    #  第二层 + 第三层：特征检测（确定性指纹 + 概率行为指纹）
    # ================================================================
    def detect_by_feature(self, context: ConversationContext) -> ModelIdentificationResult:
        result = self._empty_result()
        result.model_family = ModelFamily.OPENAI
        result.method = DetectionMethod.FEATURE

        features = self.feature_analyzer.extract(context)
        if not context.turns:
            return result

        # ---- 统计辅助参数（用于概率指纹弃权判断）----
        replies = [t.assistant_message for t in context.turns if getattr(t, "assistant_message", None)]
        total_chars = sum(len(r) for r in replies)
        turn_count = len(context.turns)
        # ---- 超短对话强制弃权（参考 gpt56 证据不足→不形成硬判）----
        # 定义：总回复字符 < 150 且 turn < 2 且无任何确定性指纹（身份声明、知识截止、代码块、拒答）
        super_short = (
            total_chars < 150
            and turn_count < 2
            and not features.self_identity_claims
            and not features.mentions_knowledge_cutoff
            and features.code_block_count == 0
            and not features.refusal_pattern
        )
        if super_short:
            result.evidence = [
                f"[特征检测弃权] 超短对话（{total_chars}字/{turn_count}轮）"
                f"且无确定性指纹，样本量不足，特征层不形成硬判"
            ]
            return result

        # ================== 确定性指纹（高可解释性）==================
        det_score_map: Dict[str, float] = {}
        det_evidence: List[str] = []

        # ---- C1: 身份自声明（"我是 GPT-4o" 等）----
        for claim in features.self_identity_claims:
            if claim in OPENAI_MODEL_ORDER:
                det_score_map[claim] = det_score_map.get(claim, 0.0) + 0.5
                det_evidence.append(f"[确定性-身份] 助手自述身份为 {claim}")
            elif claim == "OpenAI通用":
                for m in OPENAI_MODEL_ORDER:
                    det_score_map[m] = det_score_map.get(m, 0.0) + 0.05
                det_evidence.append("[确定性-身份] 助手自述为 OpenAI 训练的模型（未指明具体型号）")

        # ---- C2: 知识截止日期映射（确定性指纹）----
        # 经验映射：不同型号发布时默认的知识截止
        cutoff_map = {
            "GPT-3.5-Turbo": ["2024-01", "2023-09", "2023-07"],
            "GPT-4":         ["2024-01", "2023-12", "2023-10"],
            "GPT-4o":        ["2024-08", "2024-07", "2024-05"],
            "GPT-4o-mini":   ["2024-08", "2024-07"],
            "o1/o3":         ["2024-08", "2024-09", "2024-12", "2025-01"],
            "GPT-5.x":       ["2025-03", "2025-06", "2025-07"],
        }
        if features.mentions_knowledge_cutoff and features.training_date_pattern:
            date_str = features.training_date_pattern
            hit_count = 0
            for model, dates in cutoff_map.items():
                if any(date_str.startswith(d) or d.startswith(date_str[:4]) for d in dates):
                    det_score_map[model] = det_score_map.get(model, 0.0) + 0.35
                    hit_count += 1
            if hit_count > 0:
                det_evidence.append(
                    f"[确定性-知识截止] 助手提到知识截止 '{features.knowledge_cutoff_text.strip()}'，"
                    f"匹配 {hit_count} 个 OpenAI 型号的知识截止窗口"
                )

        # ---- C3: 代码注释风格（docstring vs line_hash + docstring 格式）----
        if features.code_comment_style or features.code_docstring_style:
            # GPT-4 系列更倾向写 Google 风格 docstring
            if features.code_docstring_style == "Google":
                for m in ["GPT-4", "GPT-4o", "GPT-5.x", "o1/o3"]:
                    det_score_map[m] = det_score_map.get(m, 0.0) + 0.15
                det_evidence.append("[确定性-代码] 使用 Google 风格 docstring，更符合 GPT-4+/o 系列习惯")
            elif features.code_docstring_style == "Sphinx":
                det_score_map["GPT-3.5-Turbo"] = det_score_map.get("GPT-3.5-Turbo", 0.0) + 0.1
                det_evidence.append("[确定性-代码] 使用 Sphinx 风格 :param/:return:，偏向旧版 GPT-3.5")
            if features.code_comment_style == "line_hash":
                det_score_map["GPT-3.5-Turbo"] = det_score_map.get("GPT-3.5-Turbo", 0.0) + 0.08

        # ---- C4: 类型提示使用率（确定性阈值判断）----
        if features.code_block_count > 0:
            thu = features.code_type_hint_usage
            if thu > 0.55:
                det_score_map["o1/o3"] = det_score_map.get("o1/o3", 0.0) + 0.25
                det_evidence.append(f"[确定性-代码] 代码类型提示使用率 {thu:.2f} 较高（>0.55），偏向 o1/o3 严谨风格")
            elif thu > 0.35:
                for m in ["GPT-4", "GPT-4o", "GPT-5.x"]:
                    det_score_map[m] = det_score_map.get(m, 0.0) + 0.12
            elif thu < 0.12 and thu > 0:
                det_score_map["GPT-3.5-Turbo"] = det_score_map.get("GPT-3.5-Turbo", 0.0) + 0.1

        # ---- C5: 思考过程可见性 + 格式（Claude 用 <thinking>，OpenAI o1 有时用隐式 COT）----
        if features.thinking_visible:
            if features.thinking_format in ("cot_text", "details_tag"):
                # "让我们一步步思考" 类表述：GPT-4 以前常见
                for m in ["GPT-4", "o1/o3"]:
                    det_score_map[m] = det_score_map.get(m, 0.0) + 0.1
                det_evidence.append(f"[确定性-推理] 可见推理过程（{features.thinking_format}）")
            else:
                # thinking_tag 是 Claude 特征，对 OpenAI 是负信号（减分）
                det_evidence.append("[确定性-推理] <thinking> 标签不是 OpenAI 惯用格式，对 OpenAI 系列降权")
                for m in OPENAI_MODEL_ORDER:
                    det_score_map[m] = det_score_map.get(m, 0.0) - 0.05

        # ---- C6: 拒答话术指纹 ----
        if features.uses_apologetic_refusal:
            # OpenAI 系列偏好 "抱歉，我无法" 开头的礼貌拒答
            for m in OPENAI_MODEL_ORDER:
                det_score_map[m] = det_score_map.get(m, 0.0) + 0.08
            det_evidence.append("[确定性-拒答] 使用道歉式拒答话术，符合 OpenAI 系列风格")
        if "limited_knowledge" in features.refusal_pattern:
            # "受限于我的知识" 是 GPT 系列特有的知识截止相关表述
            for m in ["GPT-4", "GPT-4o", "GPT-4o-mini", "GPT-3.5-Turbo"]:
                det_score_map[m] = det_score_map.get(m, 0.0) + 0.12

        # ---- C7: 表格使用 + Markdown 程度（确定性阈值）----
        if features.table_usage_freq > 0.25:
            for m in ["GPT-4o", "GPT-5.x", "GPT-4"]:
                det_score_map[m] = det_score_map.get(m, 0.0) + 0.1
            det_evidence.append(f"[确定性-格式] 表格使用频率 {features.table_usage_freq:.2f} 较高，偏向 GPT-4o/5.x")
        if features.markdown_usage_score < 0.15:
            det_score_map["GPT-3.5-Turbo"] = det_score_map.get("GPT-3.5-Turbo", 0.0) + 0.12
        if features.markdown_usage_score > 0.70:
            for m in ["o1/o3", "GPT-5.x", "GPT-4o"]:
                det_score_map[m] = det_score_map.get(m, 0.0) + 0.1

        # ---- C8: 回复长度阈值 ----
        if features.avg_reply_length > 600:
            det_score_map["o1/o3"] = det_score_map.get("o1/o3", 0.0) + 0.18
            det_evidence.append(f"[确定性-长度] 平均回复 {features.avg_reply_length:.0f} 字，较长，符合 o1/o3 长推理特征")
        elif features.avg_reply_length < 150 and features.avg_reply_length > 0:
            det_score_map["GPT-4o-mini"] = det_score_map.get("GPT-4o-mini", 0.0) + 0.12
            det_score_map["GPT-3.5-Turbo"] = det_score_map.get("GPT-3.5-Turbo", 0.0) + 0.1

        # ================== 第三层：概率行为指纹（6 个 cell + 漂移收缩）==================
        prob_scores, prob_evidences = self.feature_analyzer.compare_all_fingerprints(
            features, total_chars=total_chars, turn_count=turn_count,
        )

        # ================== 融合：确定性 + 概率 ==================
        final_scores: Dict[str, float] = {m: 0.0 for m in OPENAI_MODEL_ORDER}
        for m in OPENAI_MODEL_ORDER:
            # 确定性得分上限 0.6（因为只靠若干离散特征）
            det_s = min(0.6, det_score_map.get(m, 0.0))
            # 概率得分：归一化后乘以 0.8（漂移收缩已在内部做过）
            prob_s = prob_scores.get(m, 0.0)
            final_scores[m] = det_s * 0.6 + prob_s * 0.4
        final_evs = det_evidence + prob_evidences

        # ---- 弃权优先：若无任何有效证据（总 max < 阈值），直接 confidence=0 ----
        max_score = max(final_scores.values()) if final_scores else 0.0
        if max_score < 0.05:
            result.evidence = [f"[特征检测弃权] 最大型号得分仅 {max_score:.3f}，低于 0.05 阈值"]
            return result

        # ---- 取得分最高型号，计算置信度（参考 gpt56 margin 思路）----
        sorted_models = sorted(final_scores.items(), key=lambda kv: -kv[1])
        best_model, best_s = sorted_models[0]
        second_s = sorted_models[1][1] if len(sorted_models) > 1 else 0.0
        margin = best_s - second_s
        # 置信度 = 基础(best_s 的 sigmoid 化) × margin 增强
        base_conf = 1.0 - math.exp(-best_s * 2.0)
        margin_boost = 1.0 + min(0.5, margin * 2.0)  # 拉开与第二名差距可以最高 +50%
        confidence = min(0.90, base_conf * margin_boost)  # 特征法不超过 0.9

        # 提取版本号
        version = self._extract_version_from_features(features, best_model)

        result.model_name = best_model
        result.model_version = version
        result.confidence = confidence
        result.evidence = final_evs
        result.raw_scores = {
            "deterministic": {m: round(det_score_map.get(m, 0.0), 3) for m in OPENAI_MODEL_ORDER},
            "probability":     {m: round(prob_scores.get(m, 0.0), 3) for m in OPENAI_MODEL_ORDER},
            "final":           {m: round(v, 3) for m, v in final_scores.items()},
        }
        if confidence > 0 and len(sorted_models) > 1:
            result.evidence.append(
                f"[融合] 最高得分={best_model}({best_s:.3f})，第二名={sorted_models[1][0]}({second_s:.3f})，"
                f"margin={margin:.3f}，margin_boost={margin_boost:.2f}x"
            )
        return result

    # ================================================================
    #  辅助函数
    # ================================================================
    def _extract_version_from_meta(self, context: ConversationContext, model_name: str) -> Optional[str]:
        """从 metadata 中提取版本号（如 gpt-4o-20240806 中的 20240806）"""
        meta = getattr(context, "metadata", {}) or {}
        model_field = str(meta.get("model", ""))
        if not model_field:
            return None
        m = re.search(r"20\d{2}[\s._-]?\d{2}[\s._-]?\d{2}", model_field)
        if m:
            return m.group(0).replace(" ", "").replace(".", "").replace("-", "").replace("_", "")
        m2 = re.search(r"(?<=-)\d{2,}(?=[\s_-]|$)", model_field)
        if m2 and model_name:
            return m2.group(0)
        return None

    def _extract_version_from_features(self, features, model_name: str) -> Optional[str]:
        """从知识截止等特征反推近似版本"""
        if features.training_date_pattern:
            # 把知识截止年月作为"近似版本"返回（附说明前缀）
            return "cutoff-" + features.training_date_pattern.replace("年", "").replace("-", "").replace(".", "").replace("/", "")
        return None

    # ================================================================
    #  重写 detect()：参考 gpt56「确定性层优先 + 弃权优先 + 分层融合」
    # ================================================================
    def detect(self, context: ConversationContext) -> ModelIdentificationResult:
        """
        融合策略（严格对齐 gpt56 设计理念）：
          1. 确定性层（关键词命中 + 版本号 + metadata）优先级 **高于** 概率层
             → 当关键词法给出具体型号且置信度 >= 强判定阈值时，
                特征法只有在「置信度显著更高（差距>0.15）或 型号完全弃权(conf≈0)」时
                才能参与竞争，否则特征法只作辅助证据，不推翻关键词结论
          2. 若两方法给出相同具体型号：置信度使用概率并集 (1-(1-a)(1-b)) 合并 + boost
          3. 若两方法给出不同型号：比较「有效强度」（考虑上述确定性优先加成）
          4. 弃权优先：只有两层都不给出有效判断时，才 confidence=0
        """
        kw = self.detect_by_keyword(context)
        ft = self.detect_by_feature(context)

        result = self._empty_result()
        result.model_family = ModelFamily.OPENAI

        # --- 两方法均弃权 ---
        if kw.confidence <= 0 and ft.confidence <= 0:
            result.evidence = (kw.evidence or []) + (ft.evidence or [])
            result.method = DetectionMethod.HYBRID
            return result

        # --- 判断关键词法是否为"强判定"---
        # 强判定定义：给出具体型号名 + confidence >= 0.25
        STRONG_KEYWORD_CONF = 0.25
        kw_is_strong = bool(kw.model_name) and kw.confidence >= STRONG_KEYWORD_CONF

        # --- 两方法给出相同具体型号 ---
        if kw.model_name and ft.model_name and kw.model_name == ft.model_name:
            merged_conf = 1.0 - (1.0 - kw.confidence) * (1.0 - ft.confidence)
            # 一致时加 5% 奖励
            merged_conf = min(0.95, merged_conf * 1.05)
            result.model_name = kw.model_name
            result.model_version = kw.model_version or ft.model_version
            result.confidence = merged_conf
            result.evidence = kw.evidence + ft.evidence
            result.evidence.append(
                f"[混合] 关键词法与特征法一致给出 {kw.model_name}，"
                f"合并置信度={merged_conf:.2f}(kw={kw.confidence:.2f},ft={ft.confidence:.2f})"
            )
            result.method = DetectionMethod.HYBRID
            rs = {}
            if kw.raw_scores: rs["keyword"] = kw.raw_scores
            if ft.raw_scores: rs["feature"] = ft.raw_scores
            result.raw_scores = rs
            return result

        # --- 关键词法强判定，且特征法未给出显著更高置信度的不同型号 ---
        if kw_is_strong:
            # 特征法的有效推翻条件：
            #   要么 ft 完全无型号（弃权）→ 直接用关键词
            #   要么 ft.confidence - kw.confidence > 0.15 → 特征法证据显著更强才允许推翻
            ft_can_override = (
                bool(ft.model_name)
                and ft.confidence - kw.confidence > 0.15
            )
            if not ft_can_override:
                # 保持关键词法为主判，特征法作为辅助证据合并入 confidence（不改变型号）
                # 辅助 boost：只吸收与主判型号无直接冲突部分的特征置信度增量
                if ft.model_name == kw.model_name or ft.confidence <= 0:
                    aux_conf = ft.confidence
                else:
                    # 冲突型号：只吸收家族级部分（降权 0.5）
                    aux_conf = 0.0
                    if ft.confidence > 0:
                        aux_conf = ft.confidence * 0.3
                final_c = min(0.92, (1.0 - (1.0 - kw.confidence) * (1.0 - aux_conf)))
                result.model_name = kw.model_name
                result.model_version = kw.model_version
                result.confidence = final_c
                result.evidence = list(kw.evidence)
                if ft.confidence > 0:
                    result.evidence.append(
                        f"[混合] 关键词法强判定优先：model={kw.model_name}(kw_conf={kw.confidence:.2f})，"
                        f"特征法给出 {ft.model_name or '(系列级)'}(ft_conf={ft.confidence:.2f})，"
                        f"因差距 0.15 以内，特征法只作辅助（不推翻型号），最终 confidence={final_c:.2f}"
                    )
                    result.evidence.extend(ft.evidence[:3])
                # method 仍是 hybrid（只要特征法有非零输出）
                if ft.confidence > 0:
                    result.method = DetectionMethod.HYBRID
                else:
                    result.method = DetectionMethod.KEYWORD
                rs = {}
                if kw.raw_scores: rs["keyword"] = kw.raw_scores
                if ft.raw_scores: rs["feature"] = ft.raw_scores
                result.raw_scores = rs
                return result

        # --- 关键词法非强判定 或 特征法显著更强：按置信度取胜者 ---
        winner = kw if kw.confidence >= ft.confidence else ft
        loser = ft if winner is kw else kw
        result.model_name = winner.model_name
        result.model_version = winner.model_version
        result.confidence = winner.confidence
        result.evidence = list(winner.evidence)

        if loser.confidence > 0.01:
            result.evidence.append(
                f"[混合] {'关键词' if loser is kw else '特征'}法给出 "
                f"{loser.model_name or '系列级'}(conf={loser.confidence:.2f})，"
                f"弱于主判 {winner.model_name or '系列级'}(conf={winner.confidence:.2f})，仅作弱证据"
            )
            result.evidence.extend(loser.evidence[:3])
            if winner.model_name and loser.model_name and winner.model_name != loser.model_name:
                result.confidence = max(0.0, result.confidence - 0.05)

        if kw.confidence > 0 and ft.confidence > 0:
            result.method = DetectionMethod.HYBRID
        elif kw.confidence > 0:
            result.method = DetectionMethod.KEYWORD
        else:
            result.method = DetectionMethod.FEATURE

        rs = {}
        if kw.raw_scores: rs["keyword"] = kw.raw_scores
        if ft.raw_scores: rs["feature"] = ft.raw_scores
        if rs: result.raw_scores = rs

        return result

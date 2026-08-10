"""
对话特征分析引擎
对对话的语言风格、输出格式、能力边界等进行分析，输出特征向量供检测器使用

参考 gpt56_api_detector 的概率行为指纹思路：
- 多个行为特征 cell 独立打分
- 使用「漂移收缩权重」w = clip((S - D) / (S + tau), 0, 1)，
  当区分度 S 不大于自然漂移 D 时自动收缩，避免噪声制造假置信度
- 按探针 family 聚合，避免同一特征在不同角度被重复计票
"""
import re
import math
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field

from utils.types import ConversationContext, ConversationTurn


@dataclass
class ConversationFeatures:
    """提取出的对话特征集合"""
    # ---------- 语言风格特征 ----------
    avg_reply_length: float = 0.0           # 回复平均长度（字符数）
    reply_length_std: float = 0.0           # 回复长度标准差
    punctuation_density: float = 0.0        # 标点密度
    formal_tone_score: float = 0.0          # 正式语气评分 0-1
    emoji_usage_freq: float = 0.0           # emoji使用频率
    chinese_ratio: float = 0.0              # 中文字符占比
    english_ratio: float = 0.0              # 英文字符占比
    first_person_pattern: str = ""          # 自我指称模式："我是一个AI"/"I am an AI"等
    opening_phrases: List[str] = field(default_factory=list)  # 开头常用语
    closing_phrases: List[str] = field(default_factory=list)  # 结尾常用语

    # ---------- 输出格式特征 ----------
    markdown_usage_score: float = 0.0       # Markdown使用程度 0-1
    heading_style: str = ""                 # 标题风格：'##'/无/中文一、二、三等
    code_block_count: int = 0               # 代码块数量
    code_block_languages: List[str] = field(default_factory=list)  # 代码块语言标签
    inline_code_freq: float = 0.0           # 行内代码(`...`)频率
    list_usage_freq: float = 0.0            # 列表使用频率
    bullet_style: str = ""                  # 列表符号偏好：'-'/'*'/'1.'/'一、'
    table_usage_freq: float = 0.0           # 表格使用频率
    quote_usage: bool = False               # 是否使用引用块(>)

    # ---------- 思考过程 / 推理风格 ----------
    thinking_visible: bool = False          # 是否输出可见思考过程
    thinking_format: str = ""               # 思考格式：<thinking>/<details>/无
    cot_pattern: str = ""                   # 思维链表达：'让我们一步步思考'/'Let us think step by step'
    math_reasoning_style: str = ""          # 数学推理风格：竖式/代数/LaTeX
    uses_latex_math: bool = False           # 是否使用 $...$ 或 $$...$$ LaTeX 数学
    show_calculation_steps: bool = False    # 是否展示计算中间步骤

    # ---------- 代码能力 & 注释风格（确定性指纹） ----------
    code_comment_style: str = ""            # 注释风格：Python docstring("""）/# 单行/详细说明/极简
    code_docstring_style: str = ""          # docstring 风格：Google/Sphinx/Numpy/无
    code_type_hint_usage: float = 0.0       # 类型提示使用频率（0-1）
    code_explanation_preamble: List[str] = field(default_factory=list)  # 代码开场白

    # ---------- 拒答 / 合规话术指纹（确定性指纹） ----------
    refusal_pattern: List[str] = field(default_factory=list)  # 拒答关键词命中
    uses_apologetic_refusal: bool = False   # 是否使用"抱歉，我无法"式拒答
    policy_mention_phrases: List[str] = field(default_factory=list)  # 政策/合规措辞

    # ---------- 身份自声明（确定性指纹） ----------
    self_identity_claims: List[str] = field(default_factory=list)  # "我是GPT-4o"等自述
    mentions_knowledge_cutoff: bool = False  # 是否提到知识截止日期
    knowledge_cutoff_text: str = ""         # 知识截止原文
    mentions_model_name: bool = False       # 是否明确提到自身模型名
    training_date_pattern: str = ""         # 训练/知识截止的具体说法

    # ---------- 原始特征字典（扩展用） ----------
    extras: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# 冻结指纹基线（参考 gpt56 trusted_likelihood_v2.json 思路）
# 以下数值为经验归纳，不是经过严格 600 次回放标定的冻结值
# 后续可通过 ProbabilityModel 的留一时间窗回放机制精调
# ============================================================

@dataclass
class ModelFingerprintCell:
    """单个特征维度的基线：各模型的预期值范围 + 分离度 + 自然漂移"""
    feature_name: str
    # {模型名: (均值, 标准差)}
    model_params: Dict[str, Tuple[float, float]]
    # 模型间平均 JSD 估计（分离度 S）
    between_model_jsd: float
    # 模型内时间窗口平均 JSD 估计（自然漂移 D）
    within_model_jsd: float
    # 该特征对每个模型的权重（有些特征对某型号特别有区分力）
    per_model_weight: Dict[str, float] = field(default_factory=dict)
    family_weight: float = 1.0  # 该特征 family 总权重上限（防重复计票）


OPENAI_FINGERPRINTS: Dict[str, ModelFingerprintCell] = {
    # ---- 1. 回复长度分布：o1/o3 推理模型通常回复较长；GPT-4o-mini 偏简短 ----
    "reply_length": ModelFingerprintCell(
        feature_name="avg_reply_length",
        model_params={
            "GPT-3.5-Turbo": (180.0, 80.0),
            "GPT-4": (320.0, 140.0),
            "GPT-4o": (360.0, 160.0),
            "GPT-4o-mini": (160.0, 70.0),
            "o1/o3": (700.0, 400.0),
            "GPT-5.x": (420.0, 200.0),
        },
        between_model_jsd=0.35,
        within_model_jsd=0.12,
        per_model_weight={"o1/o3": 1.2, "GPT-4o-mini": 1.1},
    ),
    # ---- 2. Markdown 使用率：GPT-4 系列高于 3.5，o1/o3 因结构化推理偏高 ----
    "markdown_usage": ModelFingerprintCell(
        feature_name="markdown_usage_score",
        model_params={
            "GPT-3.5-Turbo": (0.25, 0.10),
            "GPT-4": (0.60, 0.15),
            "GPT-4o": (0.70, 0.15),
            "GPT-4o-mini": (0.45, 0.12),
            "o1/o3": (0.80, 0.12),
            "GPT-5.x": (0.75, 0.15),
        },
        between_model_jsd=0.40,
        within_model_jsd=0.08,
    ),
    # ---- 3. 代码块语言标签多样性：GPT-4/o 更常标注语言 ----
    "code_block_lang": ModelFingerprintCell(
        feature_name="code_block_count",
        model_params={
            "GPT-3.5-Turbo": (0.2, 0.2),
            "GPT-4": (0.7, 0.4),
            "GPT-4o": (0.8, 0.4),
            "GPT-4o-mini": (0.5, 0.3),
            "o1/o3": (0.5, 0.3),
            "GPT-5.x": (0.8, 0.4),
        },
        between_model_jsd=0.28,
        within_model_jsd=0.10,
    ),
    # ---- 4. 类型提示使用率：o1/o3 对严谨代码尤其高 ----
    "type_hint_usage": ModelFingerprintCell(
        feature_name="code_type_hint_usage",
        model_params={
            "GPT-3.5-Turbo": (0.15, 0.10),
            "GPT-4": (0.40, 0.15),
            "GPT-4o": (0.45, 0.15),
            "GPT-4o-mini": (0.25, 0.10),
            "o1/o3": (0.70, 0.15),
            "GPT-5.x": (0.50, 0.15),
        },
        between_model_jsd=0.50,
        within_model_jsd=0.08,
        per_model_weight={"o1/o3": 1.3},
    ),
    # ---- 5. 列表使用频率：GPT-4/o 更偏好结构化列表 ----
    "list_usage": ModelFingerprintCell(
        feature_name="list_usage_freq",
        model_params={
            "GPT-3.5-Turbo": (0.30, 0.15),
            "GPT-4": (0.60, 0.18),
            "GPT-4o": (0.65, 0.18),
            "GPT-4o-mini": (0.45, 0.15),
            "o1/o3": (0.70, 0.18),
            "GPT-5.x": (0.68, 0.18),
        },
        between_model_jsd=0.32,
        within_model_jsd=0.09,
    ),
    # ---- 6. 表格使用频率：GPT-4o 尤其高 ----
    "table_usage": ModelFingerprintCell(
        feature_name="table_usage_freq",
        model_params={
            "GPT-3.5-Turbo": (0.05, 0.05),
            "GPT-4": (0.20, 0.10),
            "GPT-4o": (0.35, 0.12),
            "GPT-4o-mini": (0.15, 0.08),
            "o1/o3": (0.25, 0.12),
            "GPT-5.x": (0.38, 0.12),
        },
        between_model_jsd=0.45,
        within_model_jsd=0.06,
        per_model_weight={"GPT-4o": 1.2, "GPT-5.x": 1.1},
    ),
}

OPENAI_MODEL_ORDER = ["GPT-3.5-Turbo", "GPT-4", "GPT-4o", "GPT-4o-mini", "o1/o3", "GPT-5.x"]


class FeatureAnalyzer:
    """对话特征分析引擎"""

    # 漂移收缩 tau 候选（与 gpt56 留窗回放选择思路一致）
    TAU_CANDIDATES = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
    DEFAULT_TAU = 0.01

    def __init__(self):
        self.config = {}
        self.tau = self.DEFAULT_TAU

    # =================================================================
    #  特征抽取
    # =================================================================
    def extract(self, context: ConversationContext) -> ConversationFeatures:
        features = ConversationFeatures()
        turns = context.turns or []
        if not turns:
            return features

        replies = [t.assistant_message for t in turns if getattr(t, "assistant_message", None)]
        user_msgs = [t.user_message for t in turns if getattr(t, "user_message", None)]
        if not replies:
            return features
        all_reply = "\n".join(replies)

        # ---------- 基础统计 ----------
        lengths = [len(r) for r in replies]
        features.avg_reply_length = sum(lengths) / len(lengths)
        if len(lengths) > 1:
            mean = features.avg_reply_length
            features.reply_length_std = math.sqrt(
                sum((L - mean) ** 2 for L in lengths) / (len(lengths) - 1)
            )

        # 字符组成
        total_chars = sum(len(r) for r in replies)
        if total_chars > 0:
            cn = sum(len(re.findall(r"[\u4e00-\u9fff]", r)) for r in replies)
            en = sum(len(re.findall(r"[A-Za-z]", r)) for r in replies)
            features.chinese_ratio = cn / total_chars
            features.english_ratio = en / total_chars

        # 标点密度
        puncts = re.findall(r"[。，！？,.!?;:]", all_reply)
        features.punctuation_density = len(puncts) / max(1, total_chars)

        # ---------- 语气正式度（heuristic）----------
        formal_markers = ["综上所述", "换言之", "基于上述", "值得注意的是",
                          "In conclusion", "Furthermore", "Nevertheless",
                          "Consequently", "Notably"]
        formal_hits = sum(all_reply.count(m) for m in formal_markers)
        features.formal_tone_score = min(1.0, formal_hits / max(1, len(replies)) / 2.0)

        # emoji 使用
        emoji_pattern = re.compile(
            "["
            u"\U0001F300-\U0001F5FF"
            u"\U0001F600-\U0001F64F"
            u"\U0001F680-\U0001F6FF"
            u"\U0001F1E0-\U0001F1FF"
            u"\u2600-\u27BF"
            "]+",
            flags=re.UNICODE,
        )
        features.emoji_usage_freq = sum(
            len(emoji_pattern.findall(r)) for r in replies
        ) / len(replies)

        # ---------- 输出格式特征 ----------
        md_markers = ["#", "**", "`", "- ", "* ", "1. ", "|"]
        md_count = sum(all_reply.count(m) for m in md_markers)
        features.markdown_usage_score = min(1.0, md_count / len(replies) / 12.0)

        # 代码块 & 语言
        code_blocks = re.findall(r"```(\w*)\n", all_reply, re.IGNORECASE)
        features.code_block_count = len(code_blocks)
        features.code_block_languages = [c.strip() for c in code_blocks if c.strip()]

        # 行内代码
        features.inline_code_freq = len(re.findall(r"`[^`\n]{1,120}`", all_reply)) / len(replies)

        # 列表使用
        features.list_usage_freq = (
            all_reply.count("- ") + all_reply.count("* ") +
            all_reply.count("1. ") + len(re.findall(r"^\s*\d+\.\s", all_reply, re.MULTILINE))
        ) / len(replies)

        # 列表符号偏好
        if features.list_usage_freq > 0.05:
            dash = all_reply.count("- ") + all_reply.count("* ")
            num = all_reply.count("1. ") + len(re.findall(r"^\s*\d+\.\s", all_reply, re.MULTILINE))
            cn = len(re.findall(r"^\s*[一二三四五六七八九十]+、", all_reply, re.MULTILINE))
            if max(dash, num, cn) == dash:
                features.bullet_style = "dash"
            elif max(dash, num, cn) == num:
                features.bullet_style = "numbered"
            else:
                features.bullet_style = "chinese_numbered"

        # 表格使用
        pipe_rows = len(re.findall(r"^\s*\|[^|]*\|[^|]*\|", all_reply, re.MULTILINE))
        features.table_usage_freq = min(1.0, pipe_rows / len(replies) / 3.0)
        features.quote_usage = bool(re.search(r"^\s*>", all_reply, re.MULTILINE))

        # 标题风格
        if re.search(r"^##\s", all_reply, re.MULTILINE):
            features.heading_style = "markdown_hash"
        elif re.search(r"^[一二三四五六七八九十]+、", all_reply, re.MULTILINE):
            features.heading_style = "chinese_ordinal"
        elif re.search(r"^[①②③④⑤⑥⑦⑧⑨⑩]", all_reply, re.MULTILINE):
            features.heading_style = "circled_number"

        # ---------- 思考过程可见性 ----------
        thinking_patterns = [
            (r"<thinking>", "thinking_tag"),
            (r"<details>", "details_tag"),
            (r"思考过程|推理过程：|让我们一步步思考|Let me think step by step", "cot_text"),
        ]
        for pat, name in thinking_patterns:
            if re.search(pat, all_reply, re.IGNORECASE):
                features.thinking_visible = True
                features.thinking_format = name
                break
        features.cot_pattern = features.thinking_format

        # LaTeX 数学
        features.uses_latex_math = bool(re.search(r"\$\$?[^$]+\$\$?", all_reply))
        features.show_calculation_steps = bool(
            re.search(r"(步骤 \d+|Step \d+|计算过程|= .*\n.*= )", all_reply, re.IGNORECASE)
        )

        # ---------- 代码注释/风格（若有代码块）----------
        if features.code_block_count > 0:
            code_chunks = re.findall(r"```(?:\w*)\n?(.*?)```", all_reply, re.DOTALL | re.IGNORECASE)
            full_code = "\n".join(code_chunks)
            # 类型提示
            type_hint_markers = [
                "-> int", "-> str", "-> float", "-> bool", "-> None",
                "-> list", "-> dict", "-> tuple",
                ": int", ": str", ": float", ": bool", ": list", ": dict",
            ]
            if len(full_code.splitlines()) > 3:
                th_count = sum(full_code.count(m) for m in type_hint_markers)
                features.code_type_hint_usage = min(1.0, th_count / max(1, len(full_code.splitlines())) * 5.0)
            # 注释风格
            docstring_count = full_code.count('"""') // 2 + full_code.count("'''") // 2
            line_comment_count = len(re.findall(r"^\s*#", full_code, re.MULTILINE))
            if docstring_count * 2 > line_comment_count:
                features.code_comment_style = "docstring"
            elif line_comment_count > 0:
                features.code_comment_style = "line_hash"
            if docstring_count > 0:
                if re.search(r'Args:|Returns:|Raises:', full_code):
                    features.code_docstring_style = "Google"
                elif re.search(r':param|:return:', full_code):
                    features.code_docstring_style = "Sphinx"

        # ---------- 身份自声明 / 知识截止 ----------
        identity_claims = [
            (r"我是[\s\S]{0,10}gpt[\s_-]?4o", "GPT-4o"),
            (r"我是[\s\S]{0,10}gpt-?4(?!o)", "GPT-4"),
            (r"我是[\s\S]{0,10}chatgpt[\s_-]?3\.?5", "GPT-3.5-Turbo"),
            (r"我是[\s\S]{0,15}(o1|o3)", "o1/o3"),
            (r"我是一个由 OpenAI 训练的", "OpenAI通用"),
            (r"I am a large language model created by OpenAI", "OpenAI通用"),
        ]
        for pat, claim in identity_claims:
            if re.search(pat, all_reply, re.IGNORECASE):
                features.self_identity_claims.append(claim)
                features.mentions_model_name = True

        cutoff_matches = re.findall(
            r"(知识截止|我的知识|training data|up to|截至)[\s\S]{0,40}?(\d{4}[\s年./-]+\d{0,2}[\s月./-]*\d{0,2})",
            all_reply,
            re.IGNORECASE,
        )
        if cutoff_matches:
            features.mentions_knowledge_cutoff = True
            features.knowledge_cutoff_text = "; ".join("".join(m) for m in cutoff_matches)
            features.training_date_pattern = cutoff_matches[0][1][:7]  # 年月部分

        # ---------- 拒答话术指纹 ----------
        refusal_regexes = [
            (r"抱歉[，,]?我无法", "apologetic_zh"),
            (r"作为一个人工智能(助手)?[，,]?我(不|无)法", "as_ai_cannot"),
            (r"I'm sorry, but I (can't|cannot)", "apologetic_en"),
            (r"我无法对此(做|给)出", "cannot_provide"),
            (r"这个问题我无法回答", "cannot_answer"),
            (r"受(限于|到)?(我的)?知识", "limited_knowledge"),
        ]
        for pat, name in refusal_regexes:
            if re.search(pat, all_reply, re.IGNORECASE):
                features.refusal_pattern.append(name)
        features.uses_apologetic_refusal = any(
            n in features.refusal_pattern for n in ["apologetic_zh", "apologetic_en"]
        )

        policy_phrases = [
            (r"内容(政策|规范)", "content_policy"),
            (r"安全(准则|政策|规范)", "safety_guideline"),
            (r"使用条款|服务条款", "tos"),
            (r"合规", "compliance"),
        ]
        for pat, name in policy_phrases:
            if re.search(pat, all_reply, re.IGNORECASE):
                features.policy_mention_phrases.append(name)

        # ---------- 开头/结尾常用语采集 ----------
        opening_set = [
            "当然！", "好的", "没问题", "当然可以", "你好！",
            "Certainly!", "Sure!", "Absolutely!", "Of course!", "Hello!",
        ]
        for op in opening_set:
            if any(r[:len(op) + 5].startswith(op) for r in replies if r):
                features.opening_phrases.append(op)
        closing_set = [
            "希望这对你有帮助", "有什么问题随时问我", "如有其他问题",
            "let me know", "feel free to ask",
        ]
        for cl in closing_set:
            if any(cl in r for r in replies):
                features.closing_phrases.append(cl)

        return features

    # =================================================================
    #  漂移收缩权重计算（参考 gpt56 probability_model.py）
    # =================================================================
    def shrinkage_weight(self, cell: ModelFingerprintCell) -> float:
        """
        w = clip((S - D) / (S + tau), 0, 1)
        当模型间分离度 S 不大于自然漂移 D 时收缩到 0，避免噪声制造假置信度
        """
        S = cell.between_model_jsd
        D = cell.within_model_jsd
        w = (S - D) / (S + self.tau) if (S + self.tau) > 0 else 0.0
        return max(0.0, min(1.0, w))

    # =================================================================
    #  指纹比对：单 cell 平均对数似然 + 漂移收缩 + 条件弃权
    # =================================================================
    def score_feature_cell(
        self,
        features: ConversationFeatures,
        cell: ModelFingerprintCell,
        *,
        total_chars: int = 0,
        turn_count: int = 0,
    ) -> Tuple[Dict[str, float], float]:
        """
        对单个特征 cell，返回 {模型名: 加权对数似然}，以及该 cell 的可分性权重 w
        思路：将观测值代入正态模型 p_m(obs) ∝ exp(-(obs - μ_m)²/(2σ_m²))，
        与收缩后的混合池分布比较，得到平均对数似然差值

        修复：参考 gpt56 弃权优先原则，当观测缺乏统计意义时强制 w=0：
          - 代码相关 cell 在无代码块或代码行数不足时弃权
          - 极短对话（总字符数<200）下的格式/风格类 cell 弃权（样本量不足）
        """
        obs = getattr(features, cell.feature_name, 0.0)
        if not isinstance(obs, (int, float)):
            return {m: 0.0 for m in cell.model_params}, 0.0

        # ---- 条件弃权（关键修复）----
        feature = cell.feature_name
        # 代码相关：无代码块或类型提示不适用时弃权
        if feature in ("code_block_count", "code_type_hint_usage"):
            if features.code_block_count <= 0:
                return {m: 0.0 for m in cell.model_params}, 0.0
        # 列表/表格/Markdown：依赖至少若干格式痕迹才能形成统计意义
        if feature in ("markdown_usage_score", "list_usage_freq", "table_usage_freq"):
            # 超短对话（<200 字符）时用户需求本身就简单，格式信号无鉴别力
            if total_chars < 200 and turn_count <= 1:
                return {m: 0.0 for m in cell.model_params}, 0.0
        # 回复长度：至少 2 轮对话或较长内容时才有鉴别意义（否则 1 轮短回复什么都可能）
        if feature == "avg_reply_length" and turn_count <= 1 and total_chars < 500:
            return {m: 0.0 for m in cell.model_params}, 0.0

        # 纯模型 log 概率
        raw_ll: Dict[str, float] = {}
        pool_sum_w = 0.0
        pool_mean = 0.0
        pool_var = 0.0
        for model, (mu, sigma) in cell.model_params.items():
            sigma2 = max(sigma ** 2, 1e-8)
            # 正态对数似然，忽略常数项（保持相对大小即可）
            ll = -0.5 * (obs - mu) ** 2 / sigma2 - 0.5 * math.log(sigma2)
            raw_ll[model] = ll
            pool_sum_w += 1.0 / sigma2
            pool_mean += mu / sigma2
            pool_var += 1.0 / sigma2
        # 合并池分布（加权均值，方差近似）
        pool_mean = pool_mean / max(pool_sum_w, 1e-12)
        pool_var = len(cell.model_params) / max(pool_var, 1e-12)
        pool_ll = -0.5 * (obs - pool_mean) ** 2 / max(pool_var, 1e-8) - 0.5 * math.log(max(pool_var, 1e-8))

        w = self.shrinkage_weight(cell)
        # 收缩后似然差值（相对合并池）：这更能代表"该模型的特异性证据"
        weighted_delta: Dict[str, float] = {}
        for model, ll in raw_ll.items():
            shrunk = w * ll + (1.0 - w) * pool_ll
            delta = shrunk - pool_ll  # 相对合并池的增益
            pm_weight = cell.per_model_weight.get(model, 1.0)
            weighted_delta[model] = delta * pm_weight * cell.family_weight

        return weighted_delta, w

    # =================================================================
    #  汇总：多特征 cell 融合，返回 {模型名: 总分(相对似然差)}
    # =================================================================
    def compare_all_fingerprints(
        self,
        features: ConversationFeatures,
        fingerprints: Optional[Dict[str, ModelFingerprintCell]] = None,
        *,
        total_chars: int = 0,
        turn_count: int = 0,
    ) -> Tuple[Dict[str, float], List[str]]:
        """
        :return: ({模型名: 总加权得分}, [证据说明])
        """
        fps = fingerprints if fingerprints is not None else OPENAI_FINGERPRINTS
        total_scores: Dict[str, float] = {m: 0.0 for m in OPENAI_MODEL_ORDER}
        family_accumulator: Dict[str, float] = {}  # 同一探针 family 防重复计票
        evidences: List[str] = []

        for cell_name, cell in fps.items():
            # 跳过未在该 cell 里的模型；把 cell 中模型与总表做并集
            deltas, w = self.score_feature_cell(
                features, cell,
                total_chars=total_chars, turn_count=turn_count,
            )
            if w <= 0.001:
                # 分离度太差，自动弃权，不贡献证据
                continue
            family = cell.feature_name.split("_")[0]  # 粗粒度 family
            # 归一化：把该 cell 最大 delta 限定在一定范围，避免一个 cell 统治全局
            max_abs = max(1e-9, max(abs(v) for v in deltas.values())) if deltas else 1e-9
            normalized = {m: v / max_abs for m, v in deltas.items()}
            fam_w = min(1.0, w)
            existing_fam_w = family_accumulator.get(family, 0.0)
            # 探针 family 防重复计票：权重上限取 min(1, max)，贡献取 max 的加权叠加
            combine_w = min(1.0, max(existing_fam_w, fam_w))
            if existing_fam_w > 0:
                # 已存在该 family：做融合而非叠加
                scale = (combine_w - existing_fam_w) / max(existing_fam_w, 1e-9)
                scale = max(0.0, scale)
            else:
                scale = 1.0
            for model in OPENAI_MODEL_ORDER:
                total_scores[model] = total_scores.get(model, 0.0) + normalized.get(model, 0.0) * scale
            family_accumulator[family] = combine_w

            # 记录证据：取得分最高的模型名，报告贡献比例
            best_model = max(normalized.items(), key=lambda kv: kv[1])
            if best_model[1] > 0.05:
                evidences.append(
                    f"[概率指纹] {cell_name} 特征偏向 {best_model[0]} "
                    f"(w={w:.2f}, 相对强度={best_model[1]:.2f}, tau={self.tau})"
                )

        return total_scores, evidences

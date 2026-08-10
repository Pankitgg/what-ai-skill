"""
对话特征分析引擎
对对话的语言风格、输出格式、能力边界等进行分析，输出特征向量供检测器使用

占位实现：定义接口与框架，具体特征提取逻辑待后续完善
"""
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

from utils.types import ConversationContext, ConversationTurn


@dataclass
class ConversationFeatures:
    """提取出的对话特征集合（占位，后续逐步补充）"""
    # 语言风格特征
    avg_reply_length: float = 0.0           # 回复平均长度
    punctuation_density: float = 0.0        # 标点密度
    formal_tone_score: float = 0.0          # 正式语气评分 0-1
    emoji_usage_freq: float = 0.0           # emoji使用频率
    # 输出格式特征
    markdown_usage_score: float = 0.0       # Markdown使用程度 0-1
    code_block_count: int = 0               # 代码块数量
    list_usage_freq: float = 0.0            # 列表使用频率
    thinking_visible: bool = False          # 是否输出思考过程
    # 能力边界特征（占位）
    math_reasoning_style: str = ""          # 数学推理风格
    code_comment_style: str = ""            # 代码注释风格
    refusal_pattern: str = ""               # 拒答话术模式
    # 原始特征字典（扩展用）
    extras: Dict[str, Any] = field(default_factory=dict)


class FeatureAnalyzer:
    """对话特征分析引擎（占位实现）"""

    def __init__(self):
        # 配置项，后续补充阈值等
        self.config = {}

    def extract(self, context: ConversationContext) -> ConversationFeatures:
        """
        从对话上下文中提取特征集合
        当前为占位实现：仅计算最基础的统计特征，其余字段待后续完善
        """
        features = ConversationFeatures()
        turns = context.turns or []
        if not turns:
            return features

        # ========= 基础统计 =========
        replies = [t.assistant_message for t in turns if getattr(t, "assistant_message", None)]
        if replies:
            features.avg_reply_length = sum(len(r) for r in replies) / len(replies)

        # 标点密度（简单版：统计中文句号、逗号、问号、感叹号占比）
        all_text = " ".join(replies)
        if all_text:
            import re
            puncts = re.findall(r"[。，！？,.!?]", all_text)
            features.punctuation_density = len(puncts) / len(all_text)

        # Markdown 痕迹
        md_markers = ["#", "*", "`", "- ", "1. ", "|"]
        md_count = sum(all_text.count(m) for m in md_markers)
        features.markdown_usage_score = min(1.0, md_count / max(1, len(replies)) / 10.0)

        # 代码块数量
        features.code_block_count = all_text.count("```") // 2

        # 列表使用
        features.list_usage_freq = (
            all_text.count("- ") + all_text.count("* ") + all_text.count("1. ")
        ) / max(1, len(replies))

        # 思考过程可见性（Claude 常见的 <thinking> 标签等）
        features.thinking_visible = bool(
            re.search(r"<thinking>|\[思考\]|思考过程", all_text, re.IGNORECASE)
        )

        return features

    def compare_fingerprint(
        self,
        features: ConversationFeatures,
        fingerprint: Dict[str, Any],
    ) -> float:
        """
        将提取的特征与某个模型的已知指纹进行相似度对比
        :return: 相似度得分 0.0 - 1.0
        当前为占位实现：始终返回 0.0，等待具体指纹数据
        """
        # TODO: 实现真实的指纹对比逻辑
        return 0.0

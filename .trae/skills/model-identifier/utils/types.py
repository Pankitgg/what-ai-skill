"""
类型定义模块
定义模型识别相关的数据结构
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any


class ModelFamily(str, Enum):
    """模型系列枚举"""
    OPENAI = "OpenAI"
    ANTHROPIC = "Anthropic"
    CHINESE = "Chinese"          # 国内大模型
    OPENSOURCE = "OpenSource"    # 开源/其他模型
    UNKNOWN = "Unknown"


class DetectionMethod(str, Enum):
    """识别方法枚举"""
    KEYWORD = "keyword"          # 纯关键词匹配
    FEATURE = "feature"          # 纯特征分析
    HYBRID = "hybrid"            # 混合方式


@dataclass
class ModelIdentificationResult:
    """模型识别结果"""
    model_family: ModelFamily = ModelFamily.UNKNOWN
    model_vendor: str = ""               # 厂商名，如 "OpenAI"、"阿里"
    model_name: str = ""                 # 具体型号名，如 "GPT-4o"
    model_version: Optional[str] = None  # 细分版本号，如 "20240806"
    confidence: float = 0.0              # 置信度 0.0 - 1.0
    evidence: List[str] = field(default_factory=list)  # 判定依据
    method: DetectionMethod = DetectionMethod.HYBRID   # 使用的识别方法
    raw_scores: Dict[str, float] = field(default_factory=dict)  # 各候选模型原始得分

    def to_dict(self) -> Dict[str, Any]:
        """转为字典"""
        return {
            "model_family": self.model_family.value,
            "model_vendor": self.model_vendor,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "method": self.method.value,
            "raw_scores": self.raw_scores,
        }


@dataclass
class ConversationTurn:
    """单轮对话"""
    user_message: str
    assistant_message: str


@dataclass
class ConversationContext:
    """对话上下文（用于识别的输入）"""
    turns: List[ConversationTurn] = field(default_factory=list)
    system_prompt: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)  # API响应头、模型字段等额外信息

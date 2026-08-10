"""
大模型识别器 - 主入口
对外暴露统一的识别接口，供 Skill 被触发时调用

典型用法：
    from main import identify_model_from_chat, identify_model

    # 方式1：直接从组装好的上下文识别
    result = identify_model(context)

    # 方式2：从对话历史（消息列表）识别
    messages = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！我是一个AI助手..."},
    ]
    result = identify_model_from_chat(messages)

    print(result.to_dict())
"""
import sys
import os
from typing import List, Dict, Any, Optional

# 保证模块内导入能正确解析
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

from utils.types import (
    ModelFamily,
    DetectionMethod,
    ModelIdentificationResult,
    ConversationContext,
    ConversationTurn,
)
from models.registry import global_registry
from core.keyword_matcher import KeywordMatcher
from core.feature_analyzer import FeatureAnalyzer


# ---------- 主识别流程 ----------
def identify_model(
    context: ConversationContext,
    restrict_families: Optional[List[str]] = None,
) -> ModelIdentificationResult:
    """
    核心识别函数：对对话上下文执行模型识别
    :param context: 组装好的对话上下文
    :param restrict_families: 可选，限定只在这些系列里识别（提升速度）
    :return: 识别结果
    """
    registry = global_registry

    # 确定要跑的检测器列表
    if restrict_families:
        detectors = [
            d for f in restrict_families
            if (d := registry.get(f)) is not None
        ]
    else:
        detectors = registry.all_detectors()

    if not detectors:
        return ModelIdentificationResult(
            model_family=ModelFamily.UNKNOWN,
            confidence=0.0,
            evidence=["没有可用的检测器"],
        )

    # ---------- 步骤1：各检测器独立打分 ----------
    per_family_results: List[ModelIdentificationResult] = []
    for det in detectors:
        r = det.detect(context)
        per_family_results.append(r)

    # ---------- 步骤2：综合决策 ----------
    # 规则：取置信度最高者；若全部为 0 则返回 UNKNOWN
    best = max(per_family_results, key=lambda r: r.confidence)
    if best.confidence <= 0:
        # 合并所有系列产生的证据（即使得分为0，可能有微弱线索）
        all_evidence = []
        for r in per_family_results:
            all_evidence.extend(r.evidence)
        return ModelIdentificationResult(
            model_family=ModelFamily.UNKNOWN,
            model_name="",
            confidence=0.0,
            evidence=all_evidence or ["未能识别到任何模型特征"],
            method=DetectionMethod.HYBRID,
        )

    # 标记方法
    if not best.method:
        best.method = DetectionMethod.HYBRID

    # 附加：记录其他候选得分，方便调试
    merged_raw = {}
    for r in per_family_results:
        for k, v in (r.raw_scores or {}).items():
            merged_raw[f"{r.model_family.value}:{k}"] = v
    if merged_raw:
        best.raw_scores = merged_raw

    return best


# ---------- 便捷封装：从消息列表识别 ----------
def identify_model_from_chat(
    messages: List[Dict[str, str]],
    metadata: Optional[Dict[str, Any]] = None,
) -> ModelIdentificationResult:
    """
    从标准 OpenAI 格式的消息列表构造上下文并执行识别
    :param messages: 形如 [{"role": "user", "content": "..."}, {"role": "assistant", ...}, ...]
    :param metadata: 可选，接口返回的元数据（如 model 字段、响应头等）
    """
    context = _build_context_from_messages(messages, metadata)
    return identify_model(context)


# ---------- 辅助函数 ----------
def _build_context_from_messages(
    messages: List[Dict[str, str]],
    metadata: Optional[Dict[str, Any]],
) -> ConversationContext:
    """将消息列表转换为 ConversationContext"""
    system_prompt: Optional[str] = None
    turns: List[ConversationTurn] = []

    # 分离 system prompt 和对话轮次
    buf_user: List[str] = []
    buf_assistant: List[str] = []

    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "") or ""
        if isinstance(content, list):
            # 兼容多模态 content 格式，简单拼接所有 text 段
            parts = [str(p.get("text", "")) for p in content if isinstance(p, dict)]
            content = " ".join(parts)

        if role == "system":
            system_prompt = content
        elif role == "user":
            # 若之前有未配对的 assistant，先合上一轮
            if buf_assistant and buf_user:
                turns.append(ConversationTurn(
                    user_message=" ".join(buf_user),
                    assistant_message=" ".join(buf_assistant),
                ))
                buf_user.clear()
                buf_assistant.clear()
            buf_user.append(content)
        elif role == "assistant":
            buf_assistant.append(content)

    # 处理末尾未配对
    if buf_user and buf_assistant:
        turns.append(ConversationTurn(
            user_message=" ".join(buf_user),
            assistant_message=" ".join(buf_assistant),
        ))

    return ConversationContext(
        turns=turns,
        system_prompt=system_prompt,
        metadata=metadata or {},
    )


# ---------- CLI 简单自测 ----------
if __name__ == "__main__":
    # 简单的示例自测：构造一段包含"GPT-4o"关键词的对话
    sample_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "介绍一下你自己，你是GPT-4o吗？"},
        {"role": "assistant", "content": "你好！我是基于GPT-4o构建的AI助手，可以帮你解答问题、写作和编程。"},
    ]
    sample_meta = {"model": "gpt-4o-20240806"}

    result = identify_model_from_chat(sample_messages, sample_meta)
    import json
    print("=== 识别结果示例 ===")
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))

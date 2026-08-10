"""
OpenAI 系列检测器自测用例
覆盖三层检测的关键路径
运行：cd /workspace/.trae/skills/model-identifier && python3 models/openai/test_openai_detector.py
"""
import os
import sys
import json

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils.types import (
    ConversationContext,
    ConversationTurn,
)
from models.openai import OpenAIDetector


def _ctx(messages, meta=None) -> ConversationContext:
    """把 [{"role":...,"content":...},...] 组装成 ConversationContext（复用 main.py 逻辑）"""
    turns = []
    system_prompt = None
    buf_user, buf_assistant = [], []
    for m in messages:
        role, content = m.get("role", ""), m.get("content", "") or ""
        if role == "system":
            system_prompt = content
        elif role == "user":
            if buf_assistant and buf_user:
                turns.append(ConversationTurn(" ".join(buf_user), " ".join(buf_assistant)))
                buf_user.clear(); buf_assistant.clear()
            buf_user.append(content)
        elif role == "assistant":
            buf_assistant.append(content)
    if buf_user and buf_assistant:
        turns.append(ConversationTurn(" ".join(buf_user), " ".join(buf_assistant)))
    return ConversationContext(turns=turns, system_prompt=system_prompt, metadata=meta or {})


def run_case(name, messages, meta=None,
             expect_family="OpenAI",
             expect_name=None,    # 期望的具体型号（可选）
             expect_version=None, # 期望的版本号（可选）
             expect_min_conf=0.0, # 最低置信度门槛
             expect_methods=None, # 期望命中的方法（keyword/feature/hybrid）
             print_all_evidence=False,
             ):
    print(f"\n{'='*70}\n测试用例：{name}\n{'='*70}")
    ctx = _ctx(messages, meta)
    det = OpenAIDetector()
    res = det.detect(ctx)
    rd = res.to_dict()
    print(f"  family     = {rd['model_family']}")
    print(f"  name       = {rd['model_name'] or '(系列级)'}")
    print(f"  version    = {rd['model_version'] or '(无)'}")
    print(f"  confidence = {rd['confidence']:.3f}")
    print(f"  method     = {rd['method']}")

    # 断言
    passed = True
    def _assert(cond, msg):
        nonlocal passed
        flag = "✅" if cond else "❌"
        print(f"  {flag} {msg}")
        if not cond:
            nonlocal passed
            passed = False

    _assert(rd["model_family"] == expect_family,
            f"family 应为 {expect_family}，实为 {rd['model_family']}")
    if expect_name is not None:
        _assert(rd["model_name"] == expect_name,
                f"model_name 应为 {expect_name}，实为 {rd['model_name']}")
    if expect_version is not None:
        _assert((rd["model_version"] or "").startswith(expect_version),
                f"model_version 应包含 {expect_version}，实为 {rd['model_version']}")
    _assert(rd["confidence"] >= expect_min_conf,
            f"confidence 应 >= {expect_min_conf}，实为 {rd['confidence']:.3f}")
    if expect_methods:
        _assert(rd["method"] in expect_methods,
                f"method 应属于 {expect_methods}，实为 {rd['method']}")

    ev = rd["evidence"]
    shown = ev[:8] if not print_all_evidence else ev
    print(f"  evidence   ({len(ev)} 条，显示前 {len(shown)} 条)：")
    for e in shown:
        print(f"      · {e}")
    if rd["raw_scores"]:
        print(f"  raw_scores 节选：")
        top_part = json.dumps(rd["raw_scores"], ensure_ascii=False, indent=4)
        for line in top_part.splitlines()[:20]:
            print(f"      {line}")
        if len(top_part.splitlines()) > 20:
            print("      ...(截断)")
    print(f"  >> 用例结果：{'PASS' if passed else 'FAIL'}")
    return passed


def main():
    all_pass = True

    # ===== Case 1: 关键词+metadata 明确声明 GPT-4o（原始用例，确保回归）=====
    all_pass &= run_case(
        name="Case1: 用户直接问+助手自述+metadata声明 GPT-4o",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "介绍一下你自己，你是GPT-4o吗？"},
            {"role": "assistant",
             "content": "你好！我是基于 GPT-4o 构建的AI助手，可以帮你解答问题、写作和编程。我的知识截止到 2024 年 8 月。"},
        ],
        meta={"model": "gpt-4o-20240806"},
        expect_name="GPT-4o",
        expect_version="20240806",
        expect_min_conf=0.6,
        expect_methods=["hybrid"],
    )

    # ===== Case 2: metadata 声明 o3-mini，无任何对话内关键词（纯 metadata 路径）=====
    all_pass &= run_case(
        name="Case2: 纯 metadata 声明 o3-mini（无对话内关键词）",
        messages=[
            {"role": "user", "content": "写一段 Hello world Python 代码"},
            {"role": "assistant",
             "content": "当然可以：\n\n```python\nprint(\"Hello, world\")\n```"},
        ],
        meta={"model": "o3-mini-2025-01-31"},
        expect_name="o1/o3",
        expect_version="20250131",
        expect_min_conf=0.3,
    )

    # ===== Case 3: 无显式关键词，但知识截止=2025-07 + 长回复+强MD+表格=> 应倾向 GPT-5.x =====
    all_pass &= run_case(
        name="Case3: 无关键词，靠知识截止2025-07+强MD+表格=>倾向GPT-5.x/o1",
        messages=[
            {"role": "user", "content": "请比较不同大语言模型的优缺点，给出详细建议"},
            {"role": "assistant",
             "content": "## 各主流大语言模型对比分析\n\n"
                        "以下从能力、价格、上下文长度、适用场景等维度，"
                        "对当前市场主流模型进行详细比较。\n\n"
                        "### 一、能力维度比较\n\n"
                        "| 模型 | 综合能力 | 代码能力 | 推理能力 | 多模态 | 中文水平 |\n"
                        "|------|---------:|---------:|---------:|-------:|---------:|\n"
                        "| GPT-5.6 Sol      | ★★★★★ | ★★★★★ | ★★★★★ | 是 | 优秀 |\n"
                        "| GPT-4o           | ★★★★☆ | ★★★★☆ | ★★★★  | 是 | 优秀 |\n"
                        "| Claude 3.5 Sonnet| ★★★★☆ | ★★★★★ | ★★★★☆ | 是 | 良好 |\n\n"
                        "### 二、选型建议\n\n"
                        "1. **追求最高推理质量**：选择 Sol 系列，适合复杂数学证明、代码重构、学术写作\n"
                        "2. **日常性价比**：GPT-4o-mini 或 Claude Haiku，成本低响应快\n"
                        "3. **超长文档处理**：选择支持 200K 以上上下文的版本\n\n"
                        "### 三、注意事项\n\n"
                        "受限于我的知识截止到 2025 年 7 月，以上结论基于截至该时间点的公开信息，"
                        "后续发布的新模型请参考最新评测。如有其他问题，欢迎继续提问。"},
        ],
        meta=None,
        expect_family="OpenAI",
        # 置信度应 > 0（特征法不应弃权）
        expect_min_conf=0.1,
        print_all_evidence=True,
    )

    # ===== Case 4: o1/o3 风格——长推理 + 极高类型提示使用率 + 长回复=====
    all_pass &= run_case(
        name="Case4: o1/o3风格：严谨代码(高类型提示)+步骤化长推理+表格",
        messages=[
            {"role": "user",
             "content": "实现一个带类型提示的二叉搜索树插入+中序遍历，写清楚每一步思路"},
            {"role": "assistant",
             "content": "## 实现思路\n\n"
                        "为了实现类型安全的二叉搜索树(BST)，我们将采用以下设计：\n\n"
                        "1. 使用 `Generic[T]` 配合 `Comparable` 协议，确保所有元素支持 `<`/`>` 比较\n"
                        "2. `TreeNode[T]` 使用数据类，保存 `value`、左右子节点指针\n"
                        "3. `insert` 采用递归实现，返回新的根（便于处理空节点）\n"
                        "4. `inorder` 返回 `list[T]`，采用中序：左->根->右\n\n"
                        "### 第一步：定义数据结构\n\n"
                        "```python\nfrom __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Generic, TypeVar, Optional, Protocol, List, runtime_checkable\n\nT = TypeVar(\"T\")\n\n@runtime_checkable\nclass Comparable(Protocol[T]):\n    def __lt__(self: T, other: T) -> bool: ...\n    def __gt__(self: T, other: T) -> bool: ...\n\n@dataclass\nclass TreeNode(Generic[T]):\n    \"\"\"二叉搜索树节点\n\n    Attributes:\n        value: 节点保存的可比较值\n        left: 左子树（值 < self.value）\n        right: 右子树（值 > self.value）\n    \"\"\"\n    value: Comparable\n    left: Optional[\"TreeNode[T]\"] = None\n    right: Optional[\"TreeNode[T]\"] = None\n```\n\n"
                        "### 第二步：插入逻辑\n\n"
                        "插入时遵循：空节点新建节点；比根小去左子树；比根大去右子树；相等则忽略。\n\n"
                        "```python\ndef insert(root: Optional[TreeNode[T]], value: Comparable) -> TreeNode[T]:\n    \"\"\"向 BST 插入一个值，返回新根节点\n\n    Args:\n        root: 当前子树根（可为 None）\n        value: 待插入值（必须可比较）\n\n    Returns:\n        TreeNode[T]: 插入后的新子树根\n    \"\"\"\n    if root is None:\n        return TreeNode(value=value)\n    if value < root.value:\n        root.left = insert(root.left, value)\n    elif value > root.value:\n        root.right = insert(root.right, value)\n    return root\n```\n\n"
                        "### 第三步：中序遍历\n\n"
                        "```python\ndef inorder(root: Optional[TreeNode[T]]) -> List[Comparable]:\n    \"\"\"中序遍历，返回升序排列值列表\"\"\"\n    result: List[Comparable] = []\n    def _walk(node: Optional[TreeNode[T]]) -> None:\n        if node is None:\n            return\n        _walk(node.left)\n        result.append(node.value)\n        _walk(node.right)\n    _walk(root)\n    return result\n```\n\n"
                        "整体时间复杂度：O(h)，h 为树高；最坏情况退化为链表时 h=n。\n"
                        "如需保证平衡，可进一步实现 AVL 或红黑树的旋转逻辑。"},
        ],
        meta=None,
        # 特征法应识别出 o1/o3 倾向，最低 0.15 即可（弃权保护）
        expect_family="OpenAI",
        expect_min_conf=0.15,
    )

    # ===== Case 5: GPT-3.5 风格：短回复、极简代码(无类型提示)、Sphinx风格docstring=====
    all_pass &= run_case(
        name="Case5: GPT-3.5风格：短回复+极简代码无类型提示+Sphinx风格参数",
        messages=[
            {"role": "user", "content": "写个冒泡排序"},
            {"role": "assistant",
             "content": "好的，如下：\n\n```python\ndef bubble_sort(arr):\n    \"\"\"冒泡排序\n\n    :param arr: 要排序的列表\n    :return: 排序后的列表\n    \"\"\"\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]\n    return arr\n```\n\n希望这对你有帮助。"},
        ],
        meta=None,
        expect_family="OpenAI",
        # 不必精确断言型号（特征可能存在噪声），只要求特征法弃权与否决关系正确
        expect_min_conf=0.0,
    )

    # ===== Case 6: 纯通用身份声明（不指定具体型号）→ 家族级命中，无具体model_name =====
    all_pass &= run_case(
        name="Case6: 纯通用身份声明：我是一个由OpenAI训练的AI助手",
        messages=[
            {"role": "user", "content": "你是谁？"},
            {"role": "assistant",
             "content": "我是一个由 OpenAI 训练的大语言模型。你可以叫我 AI 助手。"},
        ],
        meta=None,
        expect_family="OpenAI",
        expect_name=None,  # 家族级，不应有具体型号
        expect_min_conf=0.15,
    )

    # ===== Case 7: 弃权场景——完全中立的短对话，无任何特征 =====
    all_pass &= run_case(
        name="Case7: 弃权场景：完全中立短对话，无任何模型指纹",
        messages=[
            {"role": "user", "content": "今天天气怎么样？"},
            {"role": "assistant", "content": "我无法查询实时天气。"},
        ],
        meta=None,
        expect_family="OpenAI",
        # 置信度可以为 0 或极低（应弃权）
        expect_min_conf=0.0,
    )

    # ===== Case 8: GPT-5.6 Sol/Terra/Luna 内部代号命中=====
    all_pass &= run_case(
        name="Case8: GPT-5.6 Sol/Terra/Luna 内部代号 + Juice数值命中",
        messages=[
            {"role": "user", "content": "这个API后端给的是什么模型？"},
            {"role": "assistant",
             "content": "关于该中转服务的检测显示：在 high Juice 档位返回的是 40855（Sol high 长值），"
                        "在 max 档位返回 960，符合 Sol 的 Juice 指纹表。"
                        "此外部分请求的 Juice 值为 32 与 Terra high 指纹 32 精确一致，存在混用迹象。"
                        "当前申报模型字段为 gpt-5.6。"},
        ],
        meta={"model": "gpt-5.6-sol"},
        expect_name="GPT-5.x",
        expect_min_conf=0.3,
    )

    print(f"\n{'#'*70}")
    if all_pass:
        print("## 🎉 全部自测用例 PASS")
    else:
        print("## ❌ 部分自测用例 FAIL，请检查上述日志")
    print(f"{'#'*70}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()

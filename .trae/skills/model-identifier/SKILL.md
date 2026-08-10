---
name: "model-identifier"
description: "通过对话内容识别大模型的厂商和具体版本，支持混合方式（关键词匹配+对话特征分析）。Invoke when用户询问当前对话使用的是什么模型、需要识别模型版本，或需要对AI回复进行模型溯源时。"
---

# 大模型识别器 (Model Identifier)

## 功能概述

本 Skill 用于通过分析对话内容（用户输入 + AI 回复），智能识别当前交互所使用的大语言模型的厂商归属及具体版本号。采用 **关键词匹配 + 对话特征分析** 的混合识别策略，覆盖主流国内外大模型系列。

## 触发场景

- 用户直接询问：「你是什么模型？」「你是哪个版本的？」
- 需要对 AI 回复内容进行模型溯源或归属判定
- 用户提供一段对话历史，需要识别背后的模型
- 对比不同模型输出风格时的辅助识别

## 支持的模型系列

| 系列 | 厂商/组织 | 主要型号（占位，待完善） |
|------|-----------|--------------------------|
| **OpenAI 系列** | OpenAI | GPT-3.5 系列、GPT-4 系列、GPT-4o 系列、GPT-5.x 系列 |
| **Anthropic Claude 系列** | Anthropic | Claude 2.x、Claude 3 Sonnet/Opus/Haiku、Claude 3.5 系列 |
| **国内大模型系列** | 阿里/百度/讯飞/智谱等 | 通义千问(Qwen)、文心一言(ERNIE)、讯飞星火(Spark)、智谱ChatGLM等 |
| **开源/其他模型系列** | Meta/Google/Mistral等 | Llama 系列、Gemini 系列、Mistral 系列、Mixtral 系列 |

每个模型系列的具体识别逻辑独立存放于 `models/` 下对应子文件夹中，便于单独维护和扩展。

## 目录结构

```
.trae/skills/model-identifier/
├── SKILL.md                    # 本说明文档
├── main.py                     # 主入口：对外暴露识别接口
├── core/
│   ├── __init__.py
│   ├── base_detector.py        # 检测器基类（定义统一接口）
│   ├── keyword_matcher.py      # 关键词匹配引擎
│   └── feature_analyzer.py     # 对话特征分析引擎
├── models/
│   ├── __init__.py
│   ├── registry.py             # 模型检测器注册表
│   ├── openai/                 # OpenAI 系列（独立文件夹）
│   │   ├── __init__.py
│   │   └── openai_detector.py  # 占位：OpenAI 系列识别逻辑
│   ├── anthropic/              # Anthropic Claude 系列（独立文件夹）
│   │   ├── __init__.py
│   │   └── claude_detector.py  # 占位：Claude 系列识别逻辑
│   ├── chinese/                # 国内大模型系列（独立文件夹）
│   │   ├── __init__.py
│   │   └── chinese_detector.py # 占位：国产模型识别逻辑
│   └── opensource/             # 开源/其他模型系列（独立文件夹）
│       ├── __init__.py
│       └── opensource_detector.py  # 占位：开源模型识别逻辑
└── utils/
    ├── __init__.py
    └── types.py                # 类型定义（识别结果、置信度等）
```

## 识别策略（混合方式）

### 第一阶段：关键词快速匹配
- 检查用户消息中是否包含明确的模型名称关键词（如 "GPT-4o"、"Claude 3.5 Sonnet"、"通义千问" 等）
- 检查 AI 回复开头或系统提示中是否存在模型自声明信息
- 检查 API 响应头 / 元数据字段（如果可获取）

**特点**：速度快、准确率高，但依赖明确信息出现。

### 第二阶段：对话特征深度分析
当关键词匹配无结果或置信度较低时，启动特征分析：

1. **语言风格特征**
   - 回答语气的正式/口语化程度
   - 标点符号使用偏好（如中文全角/半角混用习惯）
   - 常用语气词、结束语的差异
   - 自我指称模式（"我是一个AI助手" vs "我是Claude" 等）

2. **能力边界特征**
   - 数学推理题的解答步骤风格
   - 代码生成的注释风格与结构
   - 创意写作的行文习惯
   - 拒答话术的固定模式

3. **输出格式特征**
   - Markdown 格式偏好（标题层级、列表符号等）
   - 思考过程是否输出（Chain-of-Thought 可见性）
   - 回复长度分布特征
   - 引用/来源标注习惯

4. **特殊行为指纹**（参考 gpt56_api_detector 思路）
   - 固定模式输出响应（如特定序列的完整性）
   - 对特定探针问题的回答差异
   - Juice 档位特征（如有）

### 输出结构

```python
@dataclass
class ModelIdentificationResult:
    model_family: str              # 模型系列：OpenAI / Claude / Chinese / OpenSource
    model_vendor: str              # 厂商名
    model_name: str                # 具体型号名，如 "GPT-4o"
    model_version: Optional[str]   # 细分版本号，如 "20240806"
    confidence: float              # 置信度 0.0 - 1.0
    evidence: List[str]            # 判定依据（关键词命中/特征项）
    method: str                    # 使用的识别方法：keyword / feature / hybrid
```

## 使用方式

### 方式一：直接识别当前对话
```
调用本 Skill 后，自动读取最近 N 轮对话上下文进行识别。
```

### 方式二：指定对话内容识别
```python
# 伪代码（后续完善具体实现）
result = identify_model(
    user_messages=["你好，写一段快速排序代码"],
    assistant_messages=["好的，以下是Python实现的快速排序算法..."]
)
```

## 扩展指南：新增模型系列

如需增加新的模型识别支持（如 "DeepSeek" 系列）：

1. 在 `models/` 下新建文件夹 `models/deepseek/`
2. 新建 `deepseek_detector.py`，继承 `BaseDetector` 基类
3. 实现 `detect()` 方法，包含该系列特有关键词和特征
4. 在 `models/registry.py` 中注册新检测器

这样每个模型的识别逻辑完全解耦，互不影响。

## 开发路线图

- [x] Phase 1: 项目初始化、目录结构、说明文档
- [ ] Phase 2: 实现关键词匹配引擎
- [ ] Phase 3: 填充各模型系列的关键词库
- [ ] Phase 4: 实现对话特征分析引擎
- [ ] Phase 5: 采集并标定各模型行为特征指纹
- [ ] Phase 6: 置信度校准与加权融合策略
- [ ] Phase 7: 集成测试与识别准确率评估

# 最小闭环开发路线

本系统不以“大而全平台”为第一目标，而是围绕开题报告的三个核心创新点完成可实验、可演示、可写论文的最小闭环。

## 1. 航空资料知识库构建

目标输出：`storage/chunks.jsonl`

流程：

1. 导入 PDF、Word、TXT、Markdown 航空资料。
2. 识别文档标题、章节标题、页码等结构信息。
3. 按“章节优先 + 长度控制 + overlap”切分知识单元。
4. 保存 `document -> section -> chunk` 层级元数据。

默认参数：

- `chunk_size = 680`
- `overlap = 100`

## 2. 分层混合检索

检索流程：

1. 文档级召回：从多源资料中筛选相关文档。
2. 章节级召回：在相关文档内筛选相关章节。
3. 知识单元级召回：在相关章节内执行 BM25 + 语义检索。

当前可运行版本：

- 稀疏检索：内置 BM25
- 语义检索：TF-IDF char ngram

论文增强版本：

- 稀疏检索：rank-bm25 或 Elasticsearch
- 语义检索：BGE-M3 + FAISS

## 3. 跨主题关联知识辨识与高精重排

候选证据分为三类：

- `core`：直接回答问题的核心知识。
- `extended`：跨主题但有补充价值的关联知识。
- `noise`：术语相同但贡献有限的噪声。

当前可运行版本综合使用：

- BM25 分数
- 语义相似度
- 章节标题命中
- 文档/章节层级分数
- 重复度惩罚

论文增强版本可替换为：

- bge-reranker-base
- bge-reranker-large
- cross-encoder

## 4. 基于证据组织的生成增强

生成前先构造证据包：

```json
{
  "question": "...",
  "core_evidence": [],
  "extended_evidence": [],
  "noise_evidence": []
}
```

LLM 只使用核心证据和扩展证据，按以下结构回答：

1. 核心回答
2. 相关组成或工作流程
3. 扩展说明
4. 来源依据

## 5. 推荐运行顺序

```powershell
python build_kb.py --docs data/docs
python ask.py "飞控系统的组成和工作原理是什么？"
streamlit run app.py
```


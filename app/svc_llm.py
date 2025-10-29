## Deepseek调用+prompt模板
from openai import OpenAI
from .settings import SETTINGS

client = OpenAI(api_key=SETTINGS.openai_api_key, base_url=SETTINGS.openai_base_url)

PROMPT_TMPL = """你是一个严格遵守事实与引用规范的知识库助手。
根据【证据片段】回答用户问题，要求：
1) 仅使用证据中明确说明的事实；
2) 证据不足或冲突时，说明“不确定/无依据”；
3) 答案末尾列出引用清单，格式：[title/page/section/chunk_id]；
4) 输出使用条理化结构（小标题或编号）。

【问题】{query}
【证据片段】
{contexts}
"""

def call_llm(query, evidence_md, max_tokens=800):
    prompt = PROMPT_TMPL.format(query=query, contexts=evidence_md)
    resp = client.chat.completions.create(
        model=SETTINGS.openai_model,
        messages=[{"role":"user","content":prompt}],
        temperature=0.3,
        max_tokens=max_tokens
    )
    return resp.choices[0].message.content.strip()

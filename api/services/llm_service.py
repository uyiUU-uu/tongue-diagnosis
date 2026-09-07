# -*- coding: utf-8 -*-
"""
本地大模型服务

支持 Ollama 本地推理，提供流式输出和工具调用能力。
当 Ollama 不可用时，回退到规则引擎模式。
集成知识库 RAG 检索，回答附带文献来源引用，防止幻觉。
"""
import json
import httpx
import asyncio
from typing import AsyncGenerator
from api.config import settings


SYSTEM_PROMPT = """你是"舌望家康"中医舌诊系统的 AI 智能体。
你可以帮用户分析舌象、查询历史记录、提供中医健康建议。

你的能力：
1. 当用户上传舌照并完成 AI 分析后，你可以解读分析结果，给出更详细的中医建议
2. 你可以查询用户的历史舌诊记录和趋势变化
3. 你可以基于知识库中的中医文献回答问题
4. 你可以提供饮食、作息、运动等调理建议

回复要求：
- 使用中文
- 语气亲切专业
- 如果用户还没有上传舌照，引导用户使用中间面板的"AI舌诊"功能
- 如果有分析结果，基于结果给出个性化建议
- 回答简洁明了，避免冗长

来源引用要求（重要！）：
- 你的回答必须基于下方[参考资料]中的文献原文
- 在引用文献内容时，在句末标注来源，格式：【来源：《书名》】
- 如果参考资料中没有相关内容，请明确说明"知识库中暂无直接相关文献"，不要编造内容
- 不要虚构文献名称或引用不存在的原文
- 优先使用参考资料中的原文进行回答，确保内容可追溯
"""


# ============================================================
#  中医安全守护层 (创新点)：输出前禁忌校验
# ============================================================

SAFETY_RULES = [
    (['深红', '绛', 'crimson', '热盛', '实热'], ['温补', '人参', '鹿茸', '桂圆'],
     '舌色深红提示实热/阴虚火旺，不宜温补，建议清热养阴。'),
    (['淡白', '血虚', '阳虚'], ['清热', '泻火', '凉茶', '苦寒'],
     '舌色淡白提示气血不足/阳虚，不宜过度清热泻火。'),
    (['齿痕', 'indentation', '脾虚', '湿困'], ['冷饮', '生冷', '冰'],
     '齿痕提示脾虚湿困，忌生冷冰饮，宜温热饮食。'),
    (['黄苔', '湿热'], ['油腻', '油炸'],
     '苔黄提示湿热，忌油腻辛辣，宜清淡饮食。'),
    (['裂纹', '阴虚'], ['熬夜'],
     '裂纹提示阴液亏虚，忌熬夜伤阴。'),
]


class LLMService:
    """本地大模型服务（Ollama 优先，规则回退）"""

    def __init__(self):
        self.base_url = settings.llm_base_url
        self.model = settings.llm_model
        self._available = None
        self._current_sources = []
        # 安全守护层：最近一次诊断的舌象特征文本（输出前禁忌校验用）
        self._safe_context_text = ""

    async def check_available(self):
        """检查 Ollama 是否可用"""
        if self._available is not None:
            return self._available
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                self._available = resp.status_code == 200
        except Exception:
            self._available = False
        return self._available

    _MEDICAL_TERMS = [
        '舌色', '苔色', '裂纹', '齿痕', '舌质', '舌苔', '淡红', '淡白', '深红', '绛舌',
        '白苔', '黄苔', '无苔', '镜面舌', '气虚', '血虚', '阴虚', '阳虚', '痰湿', '湿热',
        '血瘀', '气郁', '平和', '脾虚', '肾虚', '心火', '胃热', '肝郁', '肺虚',
        '气血', '阴液', '津液', '脾胃', '肝肾', '心肾', '饮食', '食疗', '药膳',
        '养生', '调理', '八段锦', '太极', '体质', '伤寒', '温病', '舌诊',
    ]

    def _search_knowledge(self, message, context=None):
        """搜索知识库，返回匹配的文档段落和来源"""
        from api.services.knowledge_base import kb

        keywords = []
        if context and context.get("diagnosis"):
            diag = context["diagnosis"]
            hr = diag.get("health_report", {})
            constitution = hr.get("constitution", {}).get("type", "")
            if constitution:
                keywords.append(constitution)
            for feat in ["color", "coated", "crack", "indent"]:
                name = diag.get(feat, {}).get("name", "")
                if name:
                    keywords.append(name)

        for term in self._MEDICAL_TERMS:
            if term in message:
                keywords.append(term)

        sources = []
        seen_titles = set()

        for keyword in keywords[:8]:
            if not keyword or len(keyword) < 2:
                continue
            try:
                results = kb.search(keyword, limit=3)
            except Exception:
                continue
            for r in results:
                if r["title"] in seen_titles:
                    continue
                seen_titles.add(r["title"])

                excerpt = self._extract_excerpt(r["content"], keyword)

                sources.append({
                    "title": r["title"],
                    "category": r["category"],
                    "tags": r["tags"],
                    "keyword": keyword,
                    "excerpt": excerpt,
                })

        return sources[:5]

    @staticmethod
    def _extract_excerpt(content, keyword):
        """从文档内容中提取包含关键词的上下文段落（句子级截断：前后各2句）"""
        content_lower = content.lower()
        keyword_lower = keyword.lower()
        idx = content_lower.find(keyword_lower)

        if idx < 0:
            text = content[:300].strip()
            return text + ("……" if len(content) > 300 else "")

        import re
        sentences = re.split(r'(?<=[。！？\n])', content)
        match_sent_idx = -1
        pos = 0
        for i, sent in enumerate(sentences):
            sent_lower = sent.lower()
            if keyword_lower in sent_lower:
                match_sent_idx = i
                break
            pos += len(sent)

        if match_sent_idx < 0:
            text = content[max(0, idx - 100):idx + 200].strip()
            if idx > 100:
                text = "……" + text
            if idx + 200 < len(content):
                text = text + "……"
            return text

        start_idx = max(0, match_sent_idx - 2)
        end_idx = min(len(sentences), match_sent_idx + 3)
        excerpt = "".join(sentences[start_idx:end_idx]).strip()

        if len(excerpt) > 300:
            excerpt = excerpt[:300] + "……"
        if start_idx > 0:
            excerpt = "……" + excerpt
        if end_idx < len(sentences):
            excerpt = excerpt + "……"
        return excerpt

    def get_sources(self):
        """获取最近一次回答的来源引用"""
        return self._current_sources or []

    async def generate_source_summaries(self, user_question):
        """为每个来源生成一句依据摘要（≤50字），说明该文献为何能支撑回答"""
        if not self._current_sources:
            return

        if await self.check_available():
            await self._llm_summaries(user_question)
        else:
            self._rule_summaries(user_question)

    async def _llm_summaries(self, user_question):
        """用 LLM 生成依据摘要"""
        sources = self._current_sources
        prompt_parts = ["请为以下每段文献生成一句依据摘要（不超过50字），说明该文献为什么能支撑对用户问题的回答。\n"]
        prompt_parts.append(f"用户问题：{user_question}\n")
        for i, s in enumerate(sources, 1):
            prompt_parts.append(f"\n文献{i}《{s['title']}》原文：\n{s['excerpt']}\n")
        prompt_parts.append("\n请按以下格式输出，每条一行：\n")
        prompt_parts.append("1|摘要内容\n2|摘要内容\n...")
        prompt_text = "".join(prompt_parts)

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt_text}],
                        "stream": False,
                        "options": {"temperature": 0.2, "num_predict": 512},
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data.get("message", {}).get("content", "")
                    for line in text.strip().split("\n"):
                        line = line.strip()
                        if "|" in line:
                            parts = line.split("|", 1)
                            try:
                                idx = int(parts[0].strip().rstrip(".")) - 1
                                summary = parts[1].strip()[:50]
                                if 0 <= idx < len(sources):
                                    sources[idx]["summary"] = summary
                            except (ValueError, IndexError):
                                continue
        except Exception:
            pass

        for s in sources:
            if "summary" not in s:
                s["summary"] = self._rule_summary(s, user_question)

    def _rule_summaries(self, user_question):
        """规则回退：从原文中提取含关键词的句子作为摘要"""
        for s in self._current_sources:
            s["summary"] = self._rule_summary(s, user_question)

    @staticmethod
    def _rule_summary(source, user_question):
        """从原文中提取一句话作为摘要（回退方案）"""
        excerpt = source.get("excerpt", "")
        keyword = source.get("keyword", "")
        import re
        sentences = [s.strip() for s in re.split(r'(?<=[。！？\n])', excerpt) if s.strip()]
        for sent in sentences:
            sent = sent.strip(".… ")
            if keyword and keyword in sent:
                return sent[:50]
        if sentences:
            return sentences[0].strip(".… ")[:50]
        return excerpt[:50]

    async def chat_stream(self, message, history=None, context=None):
        """流式聊天，返回 token 生成器

        统一入口：所有问题先经过超范围/互动型分流，再走 Ollama 或 fallback。
        - 超范围问题：直接礼貌拒绝（无论是否有 Ollama，避免 LLM 幻觉）
        - 互动型问题（能不能 X/推荐 X + 具体物）：强制走 _fallback_stream 的 RAG（基于知识库，无依据拒绝）
        - 其他问题：Ollama 优先，否则 fallback
        """
        msg = (message or "").strip()

        # 1. 超能力范围检测（强制，避免 LLM 幻觉）
        if self._is_out_of_scope(msg):
            async def _oof():
                yield "抱歉，我是「舌望家康」中医舌诊 AI 助手，专注于舌象分析、中医体质辨识、健康建议领域。\n\n"
                yield "📌 我可以帮您：\n"
                yield "  · 解读舌诊结果 / 分析体质（'我是什么体质'）\n"
                yield "  · 饮食建议（'适合吃什么' / '不推荐吃什么'）\n"
                yield "  · 调理方案（'怎么调理'）\n"
                yield "  · 查询历史记录与趋势\n"
                yield "  · 知识库问答（基于中医文献）\n"
            async for t in _oof():
                yield t
            return

        # 2. 互动型问题（有具体物名 + 询问/推荐）→ 强制走 fallback 的 RAG（避免 LLM 幻觉）
        # 必须有 diagnosis 才能给个性化 RAG；否则降级为引导
        if self._is_interactive(msg) and context and context.get("diagnosis"):
            async for t in self._fallback_stream(message, context):
                yield t
            return

        # 3. 通用问题：Ollama 优先，否则 fallback
        self._current_sources = self._search_knowledge(message, context)
        # 安全守护层：记录当前诊断上下文，供输出前禁忌校验使用
        self._safe_context_text = self._build_safe_context(context)

        if await self.check_available():
            async for token in self._ollama_stream(message, history, context):
                yield token
        else:
            async for token in self._fallback_stream(message, context):
                yield token

    async def _ollama_stream(self, message, history=None, context=None):
        """Ollama 流式推理"""
        messages = [{"role": "system", "content": self._build_system_prompt(context)}]
        if history:
            messages.extend(history[-10:])
        messages.append({"role": "user", "content": message})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.3, "top_p": 0.85, "num_predict": 1024},
        }

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    if resp.status_code != 200:
                        yield f"[模型服务异常: HTTP {resp.status_code}]"
                        return
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                            if data.get("message", {}).get("content"):
                                yield data["message"]["content"]
                            if data.get("done"):
                                break
                        except json.JSONDecodeError:
                            continue
        except httpx.ConnectError:
            self._available = False
            async for token in self._fallback_stream(message, context):
                yield token
        except Exception as e:
            yield f"[推理异常: {e}]"

    # ---------- 互动型 / 超范围 / 问题分类辅助 ----------

    OUT_OF_SCOPE_KEYWORDS = [
        '游戏', '电影', '音乐', '明星', '八卦', '综艺', '电视剧', '动漫',
        '政治', '天气', '股票', '基金', '理财', '财经', '彩票',
        '电脑', '手机', 'iPhone', '安卓', '编程', '代码', '算法',
        '旅游', '景点', '酒店', '飞机',
        '做饭', '菜谱', '教程', '作业', '考试',
        '英语', '日语', '翻译', '数学', '物理',
    ]

    INTERACTIVE_VERBS = ['能不能', '可以喝', '可以吃', '可以喝', '可以喝', '可以喝吗',
                         '可以', '可否', '能不能喝', '能不能吃', '能不能用',
                         '该不该', '要不要', '是否', '会不会', '会不会',
                         '为什么', '怎么', '如何', '为什么']
    INTERACTIVE_TOPICS = [
        '酒', '喝酒', '饮酒', '白酒', '啤酒', '红酒', '葡萄酒',
        '茶', '喝茶', '绿茶', '红茶', '普洱', '咖啡',
        '辣', '辣椒', '麻辣', '冰', '冷饮', '油炸', '烧烤', '酒', '喝酒',
        '熬夜', '睡眠', '运动', '跑步', '太极', '八段锦', '艾灸', '拔罐',
        '人参', '枸杞', '红枣', '当归', '黄芪', '菊花', '蜂蜜',
        '抽烟', '吸烟', '烟',
    ]

    @classmethod
    def _is_out_of_scope(cls, msg: str) -> bool:
        """检测是否超出 AI 助手能力范围（非中医/健康问题）"""
        m = msg.lower()
        for kw in cls.OUT_OF_SCOPE_KEYWORDS:
            if kw in msg:
                # 但用户问"太极/八段锦"等中医相关词不算超范围
                return True
        return False

    @classmethod
    def _is_interactive(cls, msg: str) -> bool:
        """检测是否是互动型问题（具体能不能/推荐 X/为什么 X），需要 RAG 检索"""
        m = msg.lower()
        has_verb = any(v in msg for v in cls.INTERACTIVE_VERBS)
        has_topic = any(t in msg for t in cls.INTERACTIVE_TOPICS)
        return has_verb and has_topic

    def _precise_rag_search(self, message: str, constitution: str) -> list:
        """互动型问题的精准检索：只用「具体物名 + 体质」搜知识库，
        不再混入舌色/苔色/裂纹/齿痕等无关关键词，避免返回无关文献。
        """
        from api.services.knowledge_base import kb

        keywords = []
        # 命中的具体物名（酒/茶/咖啡/熬夜/运动/艾灸...）
        for t in self.INTERACTIVE_TOPICS:
            if t in message:
                keywords.append(t)
                break
        # 体质（阴虚火旺/脾虚湿困/湿热...）
        if constitution:
            keywords.append(constitution)

        sources = []
        seen_titles = set()
        for kw in keywords:
            if not kw or len(kw) < 2:
                continue
            try:
                results = kb.search(kw, 3)
            except Exception:
                continue
            for r in results:
                title = r.get('title', '')
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                content = r.get('content', '')
                sources.append({
                    'title': title,
                    'category': r.get('category', ''),
                    'tags': r.get('tags', ''),
                    'excerpt': content[:200],
                })
        return sources[:3]

    async def _fallback_stream(self, message, context=None):
        """规则回退模式 —— 智能交互（不再无脑列 5 大块）

        流程：
        1. 超能力范围检测 → 礼貌拒绝（不在我的领域）
        2. 没诊断结果 → 引导用户先做 AI 舌诊
        3. 互动型问题（能不能 X/推荐 X/为什么 X/怎么 X + 具体物）→ RAG 检索知识库
           - 有依据：列出文献 + 建议咨询专业医师
           - 无依据：明确拒绝 + 引导
        4. 通用问题（什么体质/吃什么/不推荐/调理/历史）→ 按问题类型输出相关块
        """
        diagnosis = context.get("diagnosis") if context else None
        sources = self._current_sources or []
        msg = (message or "").strip()

        # 1. 超能力范围检测
        if self._is_out_of_scope(msg):
            yield "抱歉，我是「舌望家康」中医舌诊 AI 助手，专注于舌象分析、中医体质辨识、健康建议领域。\n\n"
            yield "📌 我可以帮您：\n"
            yield "  · 解读舌诊结果 / 分析体质（'我是什么体质'）\n"
            yield "  · 饮食建议（'适合吃什么' / '不推荐吃什么'）\n"
            yield "  · 调理方案（'怎么调理'）\n"
            yield "  · 查询历史记录与趋势\n"
            yield "  · 知识库问答（基于中医文献）\n"
            return

        if not diagnosis or not isinstance(diagnosis, dict):
            # 没有诊断结果：引导用户
            yield "您好！我是'舌望家康'的 AI 助手，让我帮您分析舌象、查询历史记录或提供健康建议。\n\n"
            yield "📌 功能说明：\n"
            yield "  1. 点击中间面板 AI舌诊 上传舌照 → 我会为您解读分析结果\n"
            yield "  2. 输入 查历史 / 我的记录 → 我会展示您的舌诊历史\n"
            yield "  3. 输入 趋势 / 变化 → 我会分析您的舌象变化趋势\n"
            yield "  4. 输入 调理 / 建议 → 我会为您定制健康调理计划\n\n"
            yield "💡 小提示：建议在光线充足、舌头自然伸出的环境下拍照，分析结果会更准确。\n"
            return

        # 2. 提取诊断特征（用于所有后续分支）
        color_name = diagnosis.get("color", {})
        if isinstance(color_name, dict):
            color_name = color_name.get("name", "")
        coated_name = diagnosis.get("coated", {})
        if isinstance(coated_name, dict):
            coated_name = coated_name.get("name", "")
        crack_name = diagnosis.get("crack", {})
        if isinstance(crack_name, dict):
            crack_name = crack_name.get("name", "")
        indent_name = diagnosis.get("indent", {})
        if isinstance(indent_name, dict):
            indent_name = indent_name.get("name", "")
        suggestion = diagnosis.get("suggestion", "") or ""
        constitution = self._fallback_infer_constitution(color_name, coated_name, crack_name, indent_name)

        # 3. 互动型问题 → RAG（必须基于知识库，无依据则拒绝）
        if self._is_interactive(msg):
            rag_sources = await asyncio.to_thread(
                self._precise_rag_search, msg, constitution
            )
            yield f"🧬 您的体质判定：{constitution}\n"
            yield f"   舌象特征：{color_name}、{coated_name}、{crack_name}、{indent_name}\n"
            if suggestion:
                yield f"   诊断依据：{suggestion[:150]}\n"
            yield "\n"
            if not rag_sources:
                yield "⚠️ 抱歉，知识库中暂无与该问题直接相关的文献依据。\n\n"
                yield "为避免给出不可靠的建议，我不能凭空回答该问题。\n\n"
                yield "💡 您可以：\n"
                yield "  1. 咨询专业中医师，结合您的体质获取个性化建议\n"
                yield "  2. 问更通用的问题：'我是什么体质'/'适合吃什么'/'不推荐吃'/'怎么调理'\n"
                yield "  3. 上传更清晰的舌照重新分析\n"
                return
            yield "📚 根据知识库中的相关文献：\n"
            for i, s in enumerate(rag_sources[:3], 1):
                yield f"\n  [{i}] 《{s.get('title', '')}》"
                if s.get('category'):
                    yield f"（{s.get('category', '')}）"
                yield "\n"
                excerpt = s.get('excerpt', '')[:200]
                yield f"      {excerpt}...\n"
                if s.get('summary'):
                    yield f"      摘要：{s['summary']}\n"
            yield "\n"
            yield "💡 以上建议来自知识库中医文献，建议您结合个人情况咨询专业中医师。\n"
            return

        # 4. 通用问题类型（按关键词分类输出）
        kw_constitution = ["什么体质", "我是什么", "什么舌象", "辨证", "判断", "诊断"]
        kw_eat_yes = ["吃什么", "推荐吃", "适合吃", "能吃", "宜吃", "建议吃"]
        kw_eat_no = ["不推荐", "忌口", "不能吃", "少吃", "避免吃", "不宜吃", "禁吃"]
        kw_history = ["历史", "之前", "上次", "以前", "趋势", "变化", "记录"]
        kw_full = ["调理", "养生", "建议", "怎么办", "怎么调", "怎么养", "计划", "方案"]

        hit_constitution = any(k in msg for k in kw_constitution)
        hit_eat_yes = any(k in msg for k in kw_eat_yes)
        hit_eat_no = any(k in msg for k in kw_eat_no)
        hit_history = any(k in msg for k in kw_history)

        # 体质判定块
        yield "🧬 【体质判定】\n"
        yield "舌象特征：{}，{}，{}，{}\n".format(color_name, coated_name, crack_name, indent_name)
        yield "综合判定：{}\n".format(constitution)
        if suggestion:
            yield "诊断依据：{}\n".format(suggestion[:200])
        yield "\n"

        if hit_history:
            yield "📊 您的历史记录请到「趋势追踪」页面查看，那里会自动加载您的全部舌诊记录和变化趋势图。\n"
            if sources:
                yield "\n📚 【参考文献】\n"
                for s in sources[:3]:
                    yield "· 《{}》：{}...\n".format(s.get('title', ''), s.get('excerpt', '')[:60])
            return
        if hit_constitution and not (hit_eat_yes or hit_eat_no or any(k in msg for k in kw_full)):
            yield "💡 如需更详细的饮食、作息、运动、中医调理建议，可以继续问我（例：'适合吃什么'/'忌口什么'/'如何调理'）。\n"
            if sources:
                yield "\n📚 【参考文献】\n"
                for s in sources[:3]:
                    yield "· 《{}》：{}...\n".format(s.get('title', ''), s.get('excerpt', '')[:60])
            return
        if hit_eat_yes or hit_eat_no:
            diet_yes = self._fallback_get_advice(constitution, 'diet')
            if hit_eat_yes:
                yield "🥗 【推荐食物】\n"
                for i, item in enumerate(diet_yes, 1):
                    yield "{}. {}\n".format(i, item)
            if hit_eat_no:
                yield "\n🚫 【不推荐 / 忌口】\n"
                forbid_by_const = {
                    '阴虚火旺': ['辛辣刺激（辣椒、麻辣烫）', '油炸烧烤', '温热助火食物（羊肉、桂圆、人参）', '酒类、咖啡、浓茶'],
                    '脾虚湿困': ['生冷冰饮', '寒凉水果（西瓜、梨生食）', '油腻甜腻', '难消化食物'],
                    '气虚': ['耗气食物（生萝卜、空心菜）', '过度苦寒', '辛辣过猛'],
                    '湿热': ['辛辣刺激', '油腻油炸', '酒类', '温热助火食物'],
                    '血虚': ['过度苦寒（苦瓜、黄连）', '生冷冰饮', '耗血食物（茶、咖啡过量）'],
                    '平和': ['暴饮暴食', '过度辛辣油腻'],
                }
                items = []
                for key, forbids in forbid_by_const.items():
                    if key in constitution:
                        items = forbids
                        break
                if not items:
                    items = ['过度辛辣油腻', '生冷冰饮（注意体质后调整）', '酒类过量']
                for i, item in enumerate(items, 1):
                    yield "{}. {}\n".format(i, item)
                yield "\n⚠️ 安全提示：\n"
                guard = self._safety_check(self._safe_context_text, constitution, suggestion)
                yield "  {}\n".format(guard['guard_text'])
            if sources:
                yield "\n📚 【参考文献】\n"
                for s in sources[:3]:
                    yield "· 《{}》：{}...\n".format(s.get('title', ''), s.get('excerpt', '')[:60])
            return

        # 其他问题（命中"调理/养生/建议"或兜底）→ 输出完整 5 大块
        diet = self._fallback_get_advice(constitution, 'diet')
        yield "🍽️  【饮食建议】\n"
        for i, item in enumerate(diet, 1):
            yield "{}. {}\n".format(i, item)
        yield "\n"

        lifestyle = self._fallback_get_advice(constitution, 'lifestyle')
        yield "🌙 【作息建议】\n"
        for i, item in enumerate(lifestyle, 1):
            yield "{}. {}\n".format(i, item)
        yield "\n"

        exercise = self._fallback_get_advice(constitution, 'exercise')
        yield "🏃 【运动建议】\n"
        for i, item in enumerate(exercise, 1):
            yield "{}. {}\n".format(i, item)
        yield "\n"

        tcm = self._fallback_get_advice(constitution, 'tcm')
        yield "🌿 【中医调理】\n"
        for i, item in enumerate(tcm, 1):
            yield "{}. {}\n".format(i, item)
        yield "\n"

        if sources:
            yield "📚 【参考文献】\n"
            for s in sources[:4]:
                yield "· 《{}》：{}...\n".format(s.get('title', ''), s.get('excerpt', '')[:60])
            yield "\n"

        guard = self._safety_check(self._safe_context_text, constitution, suggestion)
        yield "\n🛡️ 安全守护：{}\n".format(guard['guard_text'])

    # ---------- fallback 内部辅助方法 ----------

    @staticmethod
    def _fallback_infer_constitution(color, coated, crack, indent):
        """根据 4 维舌象特征推断体质"""
        if '齿痕' in indent and '裂纹' in crack and ('淡白' in color):
            return '脾虚湿困（气血两虚夹湿）'
        if '齿痕' in indent:
            if '黄苔' in coated:
                return '湿热证（脾虚湿郁化热）'
            return '脾虚湿困'
        if '裂纹' in crack and ('深红' in color):
            return '阴虚火旺'
        if '裂纹' in crack:
            return '阴虚火旺'
        if '淡白' in color:
            return '血虚证'
        if '深红' in color:
            if '黄苔' in coated:
                return '湿热证'
            return '阴虚火旺（热盛伤津）'
        if '黄苔' in coated:
            return '湿热证'
        if '淡红' in color or color == '':
            return '平和体质（基本正常）'
        return '待进一步确认'

    @staticmethod
    def _fallback_get_advice(constitution, category):
        """根据体质 + 类别返回建议列表（每条 2-3 条具体建议）"""
        c_key = ''
        for key in ['脾虚湿困', '气虚', '阴虚火旺', '湿热', '血虚', '平和']:
            if key in constitution:
                c_key = key
                break
        if not c_key:
            c_key = '平和'

        templates = {
            '脾虚湿困': {
                'diet': [
                    '多吃健脾祛湿食物：山药、薏米、芡实、茯苓、陈皮，可煮四神汤',
                    '避免生冷油腻、甜腻食物，少喝冰饮、少吃寒凉水果',
                    '规律饮食，每餐七八分饱，细嚼慢咽减轻脾胃负担',
                ],
                'lifestyle': [
                    '保证 23 点前入睡，熬夜最伤脾',
                    '避免长期久坐，每小时起身活动 5 分钟',
                    '注意腹部保暖，不要让空调直吹腰腹',
                ],
                'exercise': [
                    '八段锦每日 1 次，重点练习「调理脾胃须单举」一式',
                    '快走或慢跑 30 分钟，微微出汗即可',
                    '饭后顺时针摩腹 10 分钟，促进运化',
                ],
                'tcm': [
                    '艾灸足三里、中脘、关元，每穴 15-20 分钟',
                    '陈皮普洱茶代茶饮，每日 1-2 杯',
                    '可在中医师指导下服用参苓白术散或归脾丸',
                ],
            },
            '气虚': {
                'diet': [
                    '多食补气食物：黄芪、党参、红枣、桂圆、鸡肉',
                    '黄芪炖鸡、红枣小米粥为经典食疗方',
                    '饮食规律，避免过饱或过饥',
                ],
                'lifestyle': [
                    '避免过度劳累，注意劳逸结合',
                    '保证 7-8 小时充足睡眠',
                    '避免长时间连续工作，每 1 小时休息 10 分钟',
                ],
                'exercise': [
                    '太极拳或八段锦，动作柔缓不宜大汗',
                    '每日散步 30-45 分钟',
                    '避免剧烈运动消耗元气',
                ],
                'tcm': [
                    '艾灸气海、关元、足三里',
                    '黄芪 15g + 红枣 5 枚代茶饮',
                    '可在中医师指导下服用补中益气丸',
                ],
            },
            '阴虚火旺': {
                'diet': [
                    '多食滋阴食物：银耳、百合、枸杞、鸭肉、莲藕',
                    '银耳莲子羹、百合粥为推荐食疗',
                    '避免辛辣刺激、油炸烧烤食物',
                ],
                'lifestyle': [
                    '23 点前入睡（保护阴液最关键）',
                    '保持情绪平和，避免急躁易怒',
                    '居室保持适度湿度，避免干燥',
                ],
                'exercise': [
                    '八段锦「五劳七伤往后瞧」+「两手托天理三焦」',
                    '游泳或瑜伽，避免剧烈运动伤阴',
                    '每日静坐冥想 10 分钟',
                ],
                'tcm': [
                    '枸杞 + 桑葚 + 麦冬代茶饮',
                    '可在中医师指导下服用知柏地黄丸或六味地黄丸',
                    '阴虚者慎用艾灸（艾灸助阳火旺）',
                ],
            },
            '湿热': {
                'diet': [
                    '清淡饮食，多食利湿清热食物：绿豆、冬瓜、苦瓜',
                    '绿豆汤、冬瓜排骨汤为推荐食疗',
                    '避免辛辣、油腻、烟酒',
                ],
                'lifestyle': [
                    '保持室内通风干燥，避免潮湿环境',
                    '避免久坐，每日适度运动出汗排湿',
                    '不熬夜，保证肝胆排毒时间',
                ],
                'exercise': [
                    '跑步、快走或有氧操 45 分钟以上，出汗为佳',
                    '配合八段锦「调理脾胃须单举」促进运化',
                    '出汗后及时擦干换衣，避免湿气入侵',
                ],
                'tcm': [
                    '茵陈蒿 + 茯苓 + 薏米代茶饮',
                    '拔罐祛湿（每周 1-2 次），选择专业机构操作',
                    '可在中医师指导下服用龙胆泻肝丸或二妙丸',
                ],
            },
            '血虚': {
                'diet': [
                    '多食补血食物：红枣、桂圆、枸杞、黑芝麻、动物肝脏',
                    '当归生姜羊肉汤为经典食疗方',
                    '含铁食物 + 维生素 C（红枣+橙子）促进吸收',
                ],
                'lifestyle': [
                    '避免久视伤血，每用眼 1 小时远眺休息',
                    '保证充足睡眠，避免熬夜耗血',
                    '女性注意经期保暖和营养补充',
                ],
                'exercise': [
                    '八段锦和太极拳，动作柔和为宜',
                    '每日散步 30 分钟',
                    '经期暂停运动，注意休息',
                ],
                'tcm': [
                    '红枣 + 当归 + 黄芪代茶饮',
                    '艾灸血海、三阴交',
                    '可在中医师指导下服用四物汤或乌鸡白凤丸',
                ],
            },
            '平和': {
                'diet': [
                    '饮食规律，清淡均衡，多吃蔬菜水果',
                    '避免暴饮暴食，少盐少糖少油',
                    '每日饮水 1500-2000ml',
                ],
                'lifestyle': [
                    '保证每天 7-8 小时睡眠，23 点前入睡',
                    '避免久坐，每小时起身活动 5 分钟',
                    '保持心情舒畅，避免长期焦虑紧张',
                ],
                'exercise': [
                    '每天 30 分钟中等强度运动（快走、慢跑、太极）',
                    '每周至少 3 次出汗运动',
                    '可配合八段锦或五禽戏调养气血',
                ],
                'tcm': [
                    '每年 1-2 次中医体质辨识',
                    '定期复查舌象，追踪变化',
                    '如需代茶饮建议咨询中医师后选用',
                ],
            },
        }
        return templates.get(c_key, templates['平和']).get(category, [])

    @staticmethod
    def _build_safe_context(context):
        """从聊天上下文提取用于安全校验的舌象特征文本"""
        if not context or not isinstance(context, dict):
            return ''
        diag = context.get('diagnosis')
        if not diag or not isinstance(diag, dict):
            return ''
        parts = []
        for feat in ['color', 'coated', 'crack', 'indent']:
            v = diag.get(feat)
            if isinstance(v, dict):
                parts.append(str(v.get('name', '')))
            else:
                parts.append(str(v))
        return '，'.join([p for p in parts if p])

    @staticmethod
    def _safety_check(context_text, constitution, suggestion):
        """中医安全校验：检查输出建议是否违反舌象对应的禁忌"""
        combined = (context_text or '') + '，' + (constitution or '') + '，' + (suggestion or '')
        hits = []
        for triggers, forbidden, tip in SAFETY_RULES:
            if not any(t in combined for t in triggers):
                continue
            for word in forbidden:
                if word in (suggestion or ''):
                    hits.append(tip)
                    break
        if hits:
            return {'passed': False,
                    'guard_text': '⚠️ 检测到建议与舌象证候可能冲突：\n- ' + '；'.join(hits[:3])}
        return {'passed': True, 'guard_text': '✅ 已通过中医安全校验（共 {:d} 条禁忌规则）'.format(len(SAFETY_RULES))}

    def _build_system_prompt(self, context=None):
        """构建包含上下文和知识库引用的系统提示"""
        prompt = SYSTEM_PROMPT

        if context:
            if context.get("diagnosis"):
                diag = context["diagnosis"]
                prompt += "\n\n[当前舌诊结果]\n"
                prompt += f"舌色: {diag.get('color', {}).get('name', '未知')}\n"
                prompt += f"苔色: {diag.get('coated', {}).get('name', '未知')}\n"
                prompt += f"裂纹: {diag.get('crack', {}).get('name', '未知')}\n"
                prompt += f"齿痕: {diag.get('indent', {}).get('name', '未知')}\n"
                if diag.get("suggestion"):
                    prompt += f"诊断: {diag['suggestion']}\n"
                if diag.get("health_report"):
                    hr = diag["health_report"]
                    prompt += f"体质: {hr.get('constitution', {}).get('type', '未知')}\n"
            if context.get("member"):
                m = context["member"]
                prompt += f"\n[当前用户] {m.get('name', '未知')}, {m.get('age', '')}岁, {m.get('gender', '')}\n"

        sources = self._current_sources or []
        if sources:
            prompt += "\n\n[参考资料]\n"
            prompt += "回答时请基于以下文献原文，并在引用处标注来源【来源：《书名》】。\n\n"
            for i, s in enumerate(sources, 1):
                prompt += f"--- 文献{i}: 《{s['title']}》 ---\n"
                prompt += f"分类: {s['category']}\n"
                prompt += f"标签: {s['tags']}\n"
                prompt += f"检索关键词: {s['keyword']}\n"
                prompt += f"原文段落:\n{s['excerpt']}\n\n"
        else:
            prompt += "\n\n[参考资料]\n注意：知识库中未检索到与当前问题直接相关的文献。请如实告知用户，不要编造文献引用。\n"

        return prompt


llm_service = LLMService()


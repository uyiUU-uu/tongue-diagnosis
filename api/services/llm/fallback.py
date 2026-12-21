# -*- coding: utf-8 -*-
"""
规则引擎回退：Ollama 不可用时的本地应答

由 llm_service.py 拆分而来（P3 结构治理），为 LLMService 的 mixin 模块。
"""
import json
import httpx
import asyncio
from typing import AsyncGenerator
from api.config import settings
from api.services.diagnosis_context import constitution_type, constitution_from_features, advice_key


class FallbackMixin:
    """规则回退（mixin）"""

    async def _guarded_fallback(self, message, context=None):
        """回退路径安全包装：收集完整回答后做禁忌校验，违规则追加安全提醒。"""
        full = []
        async for tok in self._fallback_stream(message, context):
            full.append(tok)
            yield tok
        block = self.guard_answer(context, "".join(full))[1]
        if block:
            yield "\n\n" + block


    def _is_out_of_scope(self, msg: str) -> bool:
        """检测是否超出 AI 助手能力范围（非中医/健康问题）。

        命中超范围词但消息同时含中医/健康相关词时，视为在范围内，
        避免误杀"用手机拍的舌照""舌诊教程""考试前熬夜舌象"等合法提问。
        """
        hit_scope = any(kw in msg for kw in self.OUT_OF_SCOPE_KEYWORDS)
        if not hit_scope:
            return False
        # 含中医/健康术语 → 放行（否则会被错误拒答）
        return not any(t in msg for t in self.IN_SCOPE_OVERRIDE)


    @classmethod
    def _is_interactive(cls, msg: str) -> bool:
        """检测是否是互动型问题（具体物品的用量/是否需要/选择），需要 RAG 检索。

        任务 29 修复：不再只用白名单判断（无法枚举所有食物），
        先调用 parse_intent 判断 specific_question 意图，再用白名单后备。
        """
        # 优先用 parse_intent 判断 specific_question 意图
        try:
            from api.services.agent_tools import parse_intent
            intent_info = parse_intent(msg, {})
            if intent_info.get('intent') == 'specific_question':
                return True
        except Exception:
            pass
        # 白名单后备（保持向后兼容，如"可以喝茶吗"等已知互动型问题）
        m = msg.lower()
        has_verb = any(v in msg for v in cls.INTERACTIVE_VERBS)
        has_topic = any(t in msg for t in cls.INTERACTIVE_TOPICS)
        return has_verb and has_topic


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

        if diagnosis.get("rejected"):
            self._current_sources = []
            yield "本次选用的报告信息不足，不能据此解读舌象、判断体质或给出针对性的调理建议。\n\n"
            yield "请在光线均匀、舌体完整清晰的条件下重新拍摄，再完成分析。"
            return

        if diagnosis.get("history_id"):
            date = diagnosis.get("created_at")
            yield "本次使用报告 #{}{}；该记录不代表当前舌象。\n\n".format(
                diagnosis["history_id"], "（分析时间：{}）".format(date) if date else "")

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
        constitution = constitution_type(diagnosis)

        # P0-有据：拉取该舌象的文献依据，供下方【参考文献】统一渲染
        try:
            from api.services.knowledge_base import kb
            diag_cites = kb.get_citations_for_diagnosis(diagnosis)
        except Exception:
            diag_cites = []

        def _ref_lines():
            out = []
            for s in (sources or [])[:3]:
                out.append("· 《{}》：{}...".format(s.get('title', ''), s.get('excerpt', '')[:60]))
            for c in diag_cites:
                out.append("· {}".format(c))
            return out

        # 3. 互动型问题 → RAG（必须基于知识库，无依据则拒绝）
        if self._is_interactive(msg):
            # 任务 29：specific_question 意图不输出体质判定块，围绕具体对象回答
            try:
                from api.services.agent_tools import parse_intent
                intent_info = parse_intent(msg, {})
                is_specific = intent_info.get('intent') == 'specific_question'
                target_obj = intent_info.get('target_object', '')
            except Exception:
                is_specific = False
                target_obj = ''

            rag_sources = await asyncio.to_thread(
                self._precise_rag_search, msg, constitution
            )
            # 在主协程保存，供当前回答的来源卡片/摘要读取。
            self._current_sources = rag_sources

            if is_specific:
                # 具体物品问题：不输出体质判定，围绕具体对象回答
                yield f"📌 关于「{target_obj or msg}」的问题：\n\n"
                if not rag_sources:
                    yield "⚠️ 抱歉，知识库中暂无与该问题直接相关的文献依据。\n\n"
                    yield "为避免给出不可靠的建议，我不能凭空回答该问题。\n\n"
                    yield "💡 您可以：\n"
                    yield "  1. 咨询专业中医师或营养师，结合个人情况获取建议\n"
                    yield "  2. 先上传舌照完成 AI 分析，再问'我是什么体质'/'适合吃什么'\n"
                    yield "  3. 如需中医调理方案，可问'七天调理计划'/'明天吃什么'\n"
                    return
                yield "📚 根据知识库中的相关文献：\n"
                for i, s in enumerate(rag_sources[:3], 1):
                    yield f"\n  [{i}] 《{s.get('title', '')}》"
                    if s.get('category'):
                        yield f"（{s.get('category', '')}）"
                    yield "\n"
                    excerpt = s.get('excerpt', '')[:200]
                    yield f"      {excerpt}...\n"
                yield "\n💡 以上来自知识库中医文献，建议结合个人情况咨询专业中医师。\n"
                return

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
            refs = _ref_lines()
            if refs:
                yield "\n📚 【参考文献】\n"
                for line in refs:
                    yield line + "\n"
            return
        if hit_constitution and not (hit_eat_yes or hit_eat_no or any(k in msg for k in kw_full)):
            yield "💡 如需更详细的饮食、作息、运动、中医调理建议，可以继续问我（例：'适合吃什么'/'忌口什么'/'如何调理'）。\n"
            refs = _ref_lines()
            if refs:
                yield "\n📚 【参考文献】\n"
                for line in refs:
                    yield line + "\n"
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
            refs = _ref_lines()
            if refs:
                yield "\n📚 【参考文献】\n"
                for line in refs:
                    yield line + "\n"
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

    # ---------- fallback 内部辅助方法 ----------


    @staticmethod
    def _fallback_infer_constitution(color, coated, crack, indent):
        return constitution_from_features(color, coated, crack, indent)


    @staticmethod
    def _fallback_get_advice(constitution, category):
        """根据体质 + 类别返回建议列表（每条 2-3 条具体建议）"""
        c_key = advice_key(constitution) or '平和'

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

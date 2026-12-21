# -*- coding: utf-8 -*-
"""
中医健康报告生成器

根据模型返回的四维分类结果（舌色/苔色/裂纹/齿痕），
通过加权规则映射生成用户可读的舌象分析报告和健康建议。

设计要点（2026-12 重构）：
    1. 体质推断由「先命中先返回」的分支树改为加权打分，输出 主证 + 兼证，
       36 种四维组合均有确定结论，不再落入「混合体质」兜底；
    2. 新增 build_summary 逐句拼装辅助分析结论，四个维度各自贡献一句，
       同体质不同舌象的结论不再一字不差；
    3. 主证决定 diet_advice / lifestyle_advice（保持原有取值契约），
       兼证另置于 secondary_advice，供 A4 报告「建议」栏合并展示。

不依赖模型修改，纯规则映射。
"""

# ============================================================
#  各维度特征分析文案
# ============================================================

COLOR_ANALYSIS = {
    'red': {
        'title': '淡红舌',
        'summary': '舌色淡红润泽',
        'detail': '淡红舌是健康舌象的典型表现，说明气血充足、胃气旺盛、脏腑功能正常。'
                  '若伴随其他异常体征，需结合舌苔、裂纹等综合判断。',
        'severity': 'normal',
    },
    'white': {
        'title': '淡白舌',
        'summary': '舌色淡白，缺乏血色',
        'detail': '淡白舌多提示气血不足或阳虚寒盛。气血不能上荣于舌面，故舌色浅淡。'
                  '常见于贫血、慢性失血、营养不良或阳气虚弱之人，伴有畏寒肢冷、面色苍白等表现。',
        'severity': 'mild',
    },
    'crimson': {
        'title': '深红舌（绛舌）',
        'summary': '舌色深红，甚至绛紫',
        'detail': '绛舌提示热入营血，或阴虚火旺。邪热深入，耗伤阴津，舌体脉络充盈，故色深红。'
                  '多见于外感热病极期或久病阴虚火旺者，病情较红舌更重，需高度关注。',
        'severity': 'severe',
    },
}

COATED_ANALYSIS = {
    'nocoated': {
        'title': '无苔（镜面舌）',
        'summary': '舌面无苔，光洁如镜',
        'detail': '无苔多提示胃气阴大伤，舌面失去正常苔之生成。'
                  '常见于久病阴虚、胃阴枯竭或气血两虚之人，也可见于维生素B族缺乏。',
        'severity': 'moderate',
    },
    'white': {
        'title': '白苔',
        'summary': '舌苔呈白色',
        'detail': '白苔主表证、寒证。薄白苔多为正常舌苔或外感初起；'
                  '厚白苔则提示湿浊内停或寒湿困脾。若白苔滑润，多为寒湿；若白苔干燥，则可能化热伤津。',
        'severity': 'mild',
    },
    'yellow': {
        'title': '黄苔',
        'summary': '舌苔呈黄色',
        'detail': '黄苔主里证、热证。黄色越深，热邪越重。薄黄苔为热势轻浅；'
                  '黄厚苔提示湿热或痰热内蕴。若黄燥起刺，多为热盛伤津。',
        'severity': 'moderate',
    },
}

CRACK_ANALYSIS = {
    'normal': {
        'title': '无裂纹',
        'summary': '舌面平滑，无裂纹',
        'detail': '舌面光滑无裂纹，说明舌体濡润良好，阴液充足，是正常舌象的表现之一。',
        'severity': 'normal',
    },
    'crack': {
        'title': '有裂纹',
        'summary': '舌面可见裂纹',
        'detail': '裂纹舌多由精血亏虚或阴津耗损所致，舌体失于濡养而裂。'
                  '可见于营养不良、慢性消耗性疾病、B族维生素缺乏或长期阴虚之人。'
                  '裂纹的深浅和数量可反映阴伤程度。',
        'severity': 'moderate',
    },
}

INDENT_ANALYSIS = {
    'normal': {
        'title': '无齿痕',
        'summary': '舌体边缘光滑，无齿痕',
        'detail': '舌体边缘光滑无齿痕，说明脾运化功能正常，无明显湿气内困，是健康舌象的表现之一。',
        'severity': 'normal',
    },
    'indentation': {
        'title': '有齿痕',
        'summary': '舌体边缘有牙齿压痕',
        'detail': '齿痕舌多因脾虚湿盛，舌体胖大受牙齿挤压而留痕。'
                  '提示脾气虚弱或水湿内停，常伴有倦怠乏力、食欲不振、大便溏稀等脾虚表现。',
        'severity': 'mild',
    },
}

# ============================================================
#  体质档案（主证 + 兼证 共用的描述源）
# ============================================================

CONSTITUTION_PROFILES = {
    '平和质': {
        'description': '气血调和，阴阳平衡，是理想的体质状态。'
                       '脏腑功能正常，适应力强，患病率低。',
    },
    '气虚质': {
        'description': '元气不足，脏腑功能减退。常见表现为气短懒言、倦怠乏力、'
                       '自汗易感冒、食后腹胀。舌象多见舌淡有齿痕。',
    },
    '血虚质': {
        'description': '血液不足，不能濡养全身。常见表现为面色苍白或萎黄、'
                       '唇甲色淡、头晕眼花、心悸失眠。舌象多见舌淡无华。',
    },
    '阴虚质': {
        'description': '体内阴液不足，虚热内生。常见表现为手足心热、口干咽燥、'
                       '盗汗失眠、大便干燥。舌象多见舌红少苔或有裂纹。',
    },
    '湿热质': {
        'description': '湿邪与热邪相合，蕴结体内。常见表现为面部油光、'
                       '口苦口臭、大便黏滞不爽、小便黄赤。舌象多见舌红苔黄厚。',
    },
    '脾虚湿困': {
        'description': '脾气偏虚，水湿运化不力。'
                       '常见轻度乏力、食欲不佳、肢体困重、大便偏溏。',
    },
    '偏热体质': {
        'description': '体内有热象，但尚未达到深红舌的程度。'
                       '可能为暂时性热证或轻度湿热，常见口干、便秘、尿黄。',
    },
}

# ============================================================
#  加权表：每个维度取值 → {体质: 权重}
# ============================================================

FEATURE_WEIGHTS = {
    ('color', 'red'):          {'平和质': 5},
    ('color', 'white'):        {'血虚质': 5, '气虚质': 4},
    ('color', 'crimson'):      {'阴虚质': 6, '偏热体质': 2},
    ('coated', 'white'):       {'平和质': 1, '气虚质': 1},
    ('coated', 'yellow'):      {'偏热体质': 4, '湿热质': 2},
    ('coated', 'nocoated'):    {'阴虚质': 4, '气虚质': 1},
    ('crack', 'crack'):        {'阴虚质': 4, '血虚质': 1},
    ('indent', 'indentation'): {'脾虚湿困': 5, '气虚质': 3},
}

# 同分时的优先序（越靠前越优先作为主证）
CONSTITUTION_PRIORITY = ['阴虚质', '湿热质', '偏热体质', '血虚质', '气虚质', '脾虚湿困', '平和质']

# 阳性体征的中文表述
SIGN_TEXT = {
    ('color', 'white'): '舌色淡白',
    ('color', 'crimson'): '舌色深红',
    ('coated', 'yellow'): '苔色偏黄',
    ('coated', 'nocoated'): '舌面无苔',
    ('crack', 'crack'): '舌有裂纹',
    ('indent', 'indentation'): '舌边齿痕',
}

# 逐句拼装结论用的分句（正常项也要落句）
SENTENCE_BY_LABEL = {
    'color': {
        'red': '舌色淡红润泽，气血充盛',
        'white': '舌色淡白，血色不足',
        'crimson': '舌色深红，热象明显',
    },
    'coated': {
        'nocoated': '舌面无苔、光洁如镜，胃阴不足',
        'white': '舌苔薄白，无明显湿浊',
        'yellow': '舌苔色黄，提示里热',
    },
    'crack': {
        'normal': '舌面未见裂纹',
        'crack': '舌面可见裂纹，提示阴津不足',
    },
    'indent': {
        'normal': '舌边光滑无齿痕',
        'indentation': '舌边可见齿痕，提示脾虚湿盛',
    },
}


def _score_constitution(color: str, coated: str, crack: str, indent: str):
    """按四维标签加权打分，返回 (scores, signs)。"""
    scores = {name: 0 for name in CONSTITUTION_PROFILES}
    signs = []

    for task, label in (('color', color), ('coated', coated),
                        ('crack', crack), ('indent', indent)):
        weights = FEATURE_WEIGHTS.get((task, label)) or {}
        for name, weight in weights.items():
            scores[name] = scores.get(name, 0) + weight
        if (task, label) in SIGN_TEXT:
            signs.append(SIGN_TEXT[(task, label)])

    # 平和质只在四维全正常时成立，避免异常舌象被判成平和
    if not (color == 'red' and coated == 'white'
            and crack == 'normal' and indent == 'normal'):
        scores['平和质'] = 0

    return scores, signs


def _rank_constitutions(scores: dict) -> list:
    """按 (得分降序, 优先序) 排序，返回 [(体质, 得分), ...]。"""
    order = {name: i for i, name in enumerate(CONSTITUTION_PRIORITY)}

    def sort_key(item):
        name, score = item
        return (-score, order.get(name, len(order)))

    return sorted(scores.items(), key=sort_key)


def _infer_constitution(color: str, coated: str, crack: str, indent: str) -> dict:
    """根据四维结果推断体质倾向（主证 + 兼证）

    Returns:
        {
            'type': 主证体质名,
            'description': 主证描述（含兼证提示）,
            'primary': {'type': 名称, 'score': 分值},
            'secondary': [{'type': 名称, 'score': 分值}, ...],
            'signs': [阳性体征中文, ...],
        }
    """
    scores, signs = _score_constitution(color, coated, crack, indent)
    ranked = [(name, score) for name, score in _rank_constitutions(scores) if score > 0]

    if not ranked:
        # 仅在输入为未知标签时触发；已知标签组合不会走到这里
        type_name = '平和质'
        primary_score = 0
        secondary = []
    else:
        type_name, primary_score = ranked[0]
        # 兼证：得分达到主证一半以上、且自身权重足够，最多取 2 个
        threshold = max(3, primary_score * 0.5)
        secondary = [
            {'type': name, 'score': score}
            for name, score in ranked[1:]
            if score >= threshold and name != type_name
        ][:2]

    description = CONSTITUTION_PROFILES.get(type_name, {}).get('description', '')
    if secondary:
        names = '、'.join(item['type'] for item in secondary)
        description = f'{description}兼见{names}倾向，调理时需一并兼顾。'

    return {
        'type': type_name,
        'description': description,
        'primary': {'type': type_name, 'score': primary_score},
        'secondary': secondary,
        'signs': signs,
    }


def build_summary(color: str, coated: str, crack: str, indent: str,
                  constitution: dict) -> str:
    """逐句拼装辅助分析结论。

    四个维度各自贡献一句，再叠加体质判读，因此 36 种组合会得到 36 种不同的结论，
    不再出现「同一体质的人报告一字不差」。
    """
    sentences = []
    for task, label in (('color', color), ('coated', coated),
                        ('crack', crack), ('indent', indent)):
        sentence = SENTENCE_BY_LABEL.get(task, {}).get(label)
        if sentence:
            sentences.append(sentence)

    primary = (constitution or {}).get('type') or '平和质'
    verdict = f'四维合参，以{primary}为主'
    secondary = (constitution or {}).get('secondary') or []
    if secondary:
        names = '、'.join(item['type'] for item in secondary)
        verdict += f'，兼见{names}倾向'
    sentences.append(verdict)

    return '；'.join(sentences) + '。'


# ============================================================
#  饮食建议
# ============================================================

DIET_ADVICE = {
    '阴虚质': '宜食滋阴养血之物，如银耳、百合、枸杞、鸭肉、莲藕、梨。'
              '忌辛辣燥热之物，如辣椒、花椒、羊肉、烧烤。避免煎炸食品。',
    '阴虚火旺': '宜食滋阴降火之物，如绿豆、冬瓜、苦瓜、鸭肉、银耳。'
                '忌辛辣燥热、温补之品。可适量饮用菊花茶、决明子茶。',
    '阴虚倾向': '宜食养阴润燥之物，如蜂蜜、雪梨、百合、山药、芝麻。'
                '减少辛辣刺激食物，避免熬夜伤阴。',
    '湿热质': '宜食清热利湿之物，如薏苡仁、冬瓜、绿豆、赤小豆、苦瓜。'
              '忌肥甘厚味、甜食、酒类。饮食宜清淡，少油少盐。',
    '偏热体质': '宜食清热生津之物，如西瓜、黄瓜、芹菜、绿豆。'
                '减少辛辣油腻，可饮菊花茶、绿茶。多食蔬果。',
    '气虚质': '宜食益气健脾之物，如山药、莲子、红枣、黄芪、鸡肉、小米。'
              '忌生冷寒凉、油腻难消化的食物。少食多餐，细嚼慢咽。',
    '血虚质': '宜食养血之物，如红枣、桂圆、当归、菠菜、猪肝、黑芝麻。'
              '忌过度节食。注意补充铁质和蛋白质。',
    '脾虚湿困': '宜食健脾祛湿之物，如山药、薏苡仁、茯苓、扁豆、陈皮。'
                '忌生冷瓜果、甜腻食物。饮食规律，不暴饮暴食。',
    '平和质': '饮食均衡即可，注意规律饮食、不过食辛辣油腻、'
              '适当摄入五谷杂粮和新鲜蔬果。保持良好的饮食习惯。',
    '混合体质': '建议根据主要不适症状调整饮食，必要时咨询中医师'
                '进行个体化膳食指导。总体以清淡、均衡、规律为原则。',
}

# ============================================================
#  作息建议
# ============================================================

LIFESTYLE_ADVICE = {
    '阴虚质': '保证充足睡眠，晚上11点前入睡。避免熬夜和过度劳累。'
              '适度运动，不宜剧烈出汗。可练习八段锦、太极拳等柔和功法。保持心情舒畅。',
    '阴虚火旺': '午间适当休息，避免午间烈日下外出。保持室内湿润。'
                '运动宜选傍晚，以散步、瑜伽为宜。避免情绪急躁。',
    '阴虚倾向': '注意作息规律，避免长期熬夜。工作间隙适当休息，'
                '避免过度用眼和用脑。保持室内空气湿润。',
    '湿热质': '避免长期处于潮湿闷热环境。适度运动出汗有助排湿，'
              '但运动后及时擦干换衣。保持居住环境通风干燥。戒烟限酒。',
    '偏热体质': '避免长时间日晒和高温环境。保证充足饮水，每天不少于1500ml。'
                '适当运动，以有氧运动为宜。保持情绪平稳。',
    '气虚质': '避免过度劳累和剧烈运动。宜进行缓和的运动如散步、太极拳、八段锦。'
              '保证充足睡眠，午间可小憩15-30分钟。注意保暖，避免受凉。',
    '血虚质': '保证充足睡眠，不熬夜。避免长时间用眼。'
              '适度运动促进气血运行，但不宜过量。注意补充营养。保持心情愉悦。',
    '脾虚湿困': '避免久坐久卧，适度运动促进脾运化。饮食定时定量。'
                '注意腹部保暖，避免受凉。保持居住环境干燥通风。',
    '平和质': '保持现有的良好作息习惯。建议每天7-8小时睡眠，'
              '每周3-5次适度运动。保持心情愉快，劳逸结合。',
    '混合体质': '建议先调整作息规律，保证充足睡眠和适度运动。'
                '结合具体症状咨询专业医师，制定个性化的调理方案。',
}

# ============================================================
#  复查建议
# ============================================================

def _generate_review_advice(constitution_type: str, rejected: bool, max_severity: str) -> str:
    """生成复查建议"""
    if rejected:
        return '本次舌象识别效果不佳，建议在光线充足的环境下重新拍摄清晰的舌部照片后再次分析。'

    if max_severity == 'severe':
        return '当前舌象提示身体有较明显的热盛或阴伤倾向，建议1-2周内前往中医门诊就诊，' \
               '由专业医师面诊后制定调理方案。期间注意观察症状变化。'

    if max_severity == 'moderate':
        return f'当前舌象提示「{constitution_type}」倾向，建议2-4周后复查舌象，观察变化趋势。' \
               '如伴有明显不适症状（如口干、乏力、失眠等），建议及时就诊中医师。'

    if max_severity == 'mild':
        return f'当前舌象有轻度异常（{constitution_type}），建议4-6周后复查舌象。' \
               '注意调整饮食和作息，观察舌象是否改善。'

    # normal
    return '舌象状况良好，建议每季度自查一次舌象，持续关注健康变化。' \
           '保持良好的饮食和作息习惯，维持健康状态。'


# ============================================================
#  主入口
# ============================================================

def generate_health_report(
    color_raw: str,
    coated_raw: str,
    crack_raw: str,
    indent_raw: str,
    rejected: bool = False,
) -> dict:
    """根据四维分类的原始标签生成完整健康报告

    Args:
        color_raw:  舌色原始标签，如 'red', 'white', 'crimson'
        coated_raw: 苔色原始标签，如 'white', 'yellow', 'nocoated'
        crack_raw:  裂纹原始标签，如 'normal', 'crack'
        indent_raw: 齿痕原始标签，如 'normal', 'indentation'
        rejected:   模型是否拒绝诊断

    Returns:
        dict 包含各维度分析和健康建议
    """
    # 拒诊意味着这些分类不足以支持报告解读，不能继续根据同一组
    # 标签推断体质或给出针对性的饮食、作息建议。保留结构供历史和
    # 前端兼容使用，但不把“不确定”伪装成正常或某种体质。
    if rejected:
        unavailable = {
            'title': '暂无法判断',
            'summary': '本次信息不足，暂不解读该项。',
            'detail': '请重新拍摄清晰、完整的舌部照片后再次分析。',
            'severity': 'unknown',
        }
        return {
            'color_analysis': dict(unavailable),
            'coated_analysis': dict(unavailable),
            'crack_analysis': dict(unavailable),
            'indent_analysis': dict(unavailable),
            'constitution': {
                'type': '暂不能判断',
                'description': '本次识别信息不足，尚未形成可供解读的体质结果。',
                'primary': None,
                'secondary': [],
                'signs': [],
            },
            'diet_advice': '',
            'lifestyle_advice': '',
            'review_advice': _generate_review_advice('', True, 'unknown'),
            'summary': '',
            'secondary_advice': '',
        }

    # 各维度分析
    color_info = COLOR_ANALYSIS.get(color_raw, {
        'title': color_raw, 'summary': '未知舌色',
        'detail': '暂无该舌色的分析数据。', 'severity': 'unknown',
    })
    coated_info = COATED_ANALYSIS.get(coated_raw, {
        'title': coated_raw, 'summary': '未知苔色',
        'detail': '暂无该苔色的分析数据。', 'severity': 'unknown',
    })
    crack_info = CRACK_ANALYSIS.get(crack_raw, {
        'title': crack_raw, 'summary': '未知',
        'detail': '暂无该裂纹状态的分析数据。', 'severity': 'unknown',
    })
    indent_info = INDENT_ANALYSIS.get(indent_raw, {
        'title': indent_raw, 'summary': '未知',
        'detail': '暂无该齿痕状态的分析数据。', 'severity': 'unknown',
    })

    # 综合体质推断（主证 + 兼证）
    constitution = _infer_constitution(color_raw, coated_raw, crack_raw, indent_raw)

    # 饮食建议：主证决定主文案，兼证另置，供报告合并展示
    diet = DIET_ADVICE.get(constitution['type'],
        '建议保持饮食均衡，清淡为主，规律进食。如有特殊不适，请咨询专业医师。')

    # 作息建议
    lifestyle = LIFESTYLE_ADVICE.get(constitution['type'],
        '建议保持规律作息，充足睡眠，适度运动。如有特殊不适，请咨询专业医师。')

    secondary_advice = ''
    secondary = constitution.get('secondary') or []
    if secondary:
        notes = []
        for item in secondary:
            name = item['type']
            if name in DIET_ADVICE:
                notes.append(f'{name}：{DIET_ADVICE[name]}')
        if notes:
            secondary_advice = '兼证调理：' + ' '.join(notes)

    # 最高严重程度
    severity_order = {'normal': 0, 'unknown': 0, 'mild': 1, 'moderate': 2, 'severe': 3}
    severities = [color_info['severity'], coated_info['severity'],
                  crack_info['severity'], indent_info['severity']]
    max_severity = max(severities, key=lambda s: severity_order.get(s, 0))

    # 复查建议
    review = _generate_review_advice(constitution['type'], rejected, max_severity)

    # 逐句拼装结论
    summary = build_summary(color_raw, coated_raw, crack_raw, indent_raw, constitution)

    return {
        'color_analysis': color_info,
        'coated_analysis': coated_info,
        'crack_analysis': crack_info,
        'indent_analysis': indent_info,
        'constitution': constitution,
        'diet_advice': diet,
        'lifestyle_advice': lifestyle,
        'review_advice': review,
        'summary': summary,
        'secondary_advice': secondary_advice,
    }

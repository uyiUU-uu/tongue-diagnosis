# -*- coding: utf-8 -*-
"""
中医健康报告生成器

根据模型返回的四维分类结果（舌色/苔色/裂纹/齿痕），
通过规则映射生成用户可读的舌象分析报告和健康建议。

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
#  综合体质倾向推断
# ============================================================

def _infer_constitution(color: str, coated: str, crack: str, indent: str) -> dict:
    """根据四维结果推断体质倾向"""

    # 深红 + 有裂纹 → 阴虚质
    if color == 'crimson' and crack == 'crack':
        return {
            'type': '阴虚质',
            'description': '体内阴液不足，虚热内生。常见表现为手足心热、口干咽燥、'
                           '盗汗失眠、大便干燥。舌象多见舌红少苔或有裂纹。',
        }

    # 深红（无裂纹）→ 湿热质 / 阴虚火旺
    if color == 'crimson':
        if coated == 'yellow':
            return {
                'type': '湿热质',
                'description': '湿邪与热邪相合，蕴结体内。常见表现为面部油光、'
                               '口苦口臭、大便黏滞不爽、小便黄赤。舌象多见舌红苔黄厚。',
            }
        return {
            'type': '阴虚火旺',
            'description': '阴液亏虚，虚火上炎。常见表现为潮热颧红、五心烦热、'
                           '口干不欲饮、舌红少苔。',
        }

    # 淡白 + 有齿痕 → 气虚质 / 阳虚质
    if color == 'white' and indent == 'indentation':
        return {
            'type': '气虚质',
            'description': '元气不足，脏腑功能减退。常见表现为气短懒言、倦怠乏力、'
                           '自汗易感冒、食后腹胀。舌象多见舌淡有齿痕。',
        }

    # 淡白 + 无齿痕 → 血虚质
    if color == 'white':
        return {
            'type': '血虚质',
            'description': '血液不足，不能濡养全身。常见表现为面色苍白或萎黄、'
                           '唇甲色淡、头晕眼花、心悸失眠。舌象多见舌淡无华。',
        }

    # 淡红 + 白苔 + 无异常 → 平和质
    if color == 'red' and coated == 'white' and crack == 'normal' and indent == 'normal':
        return {
            'type': '平和质',
            'description': '气血调和，阴阳平衡，是理想的体质状态。'
                           '脏腑功能正常，适应力强，患病率低。',
        }

    # 淡红 + 黄苔 → 偏热体质
    if color == 'red' and coated == 'yellow':
        return {
            'type': '偏热体质',
            'description': '体内有热象，但尚未达到深红舌的程度。'
                           '可能为暂时性热证或轻度湿热，常见口干、便秘、尿黄。',
        }

    # 淡红 + 有裂纹 → 阴虚倾向
    if color == 'red' and crack == 'crack':
        return {
            'type': '阴虚倾向',
            'description': '存在阴液不足的倾向，但程度较轻。'
                           '注意养阴润燥，避免熬夜和辛辣饮食。',
        }

    # 淡红 + 有齿痕 → 脾虚湿困
    if color == 'red' and indent == 'indentation':
        return {
            'type': '脾虚湿困',
            'description': '脾气偏虚，水湿运化不力。'
                           '常见轻度乏力、食欲不佳、肢体困重、大便偏溏。',
        }

    # 默认
    return {
        'type': '混合体质',
        'description': '当前舌象特征较为复杂，涉及多个方面的偏颇。'
                       '建议结合全身症状综合判断，咨询专业中医师。',
    }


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

    # 综合体质推断
    constitution = _infer_constitution(color_raw, coated_raw, crack_raw, indent_raw)

    # 饮食建议
    diet = DIET_ADVICE.get(constitution['type'],
        '建议保持饮食均衡，清淡为主，规律进食。如有特殊不适，请咨询专业医师。')

    # 作息建议
    lifestyle = LIFESTYLE_ADVICE.get(constitution['type'],
        '建议保持规律作息，充足睡眠，适度运动。如有特殊不适，请咨询专业医师。')

    # 最高严重程度
    severity_order = {'normal': 0, 'unknown': 0, 'mild': 1, 'moderate': 2, 'severe': 3}
    severities = [color_info['severity'], coated_info['severity'],
                  crack_info['severity'], indent_info['severity']]
    max_severity = max(severities, key=lambda s: severity_order.get(s, 0))

    # 复查建议
    review = _generate_review_advice(constitution['type'], rejected, max_severity)

    return {
        'color_analysis': color_info,
        'coated_analysis': coated_info,
        'crack_analysis': crack_info,
        'indent_analysis': indent_info,
        'constitution': constitution,
        'diet_advice': diet,
        'lifestyle_advice': lifestyle,
        'review_advice': review,
    }

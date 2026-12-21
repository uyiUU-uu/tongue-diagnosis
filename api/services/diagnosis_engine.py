# -*- coding: utf-8 -*-
"""
诊断规则引擎 (修复审查问题 #2, #19)

从 main_window.py 中的 DIAGNOSIS_TABLE 提取，独立为模块。

修复点:
  #2:  使用 ClassificationResult 对象而非裸元组
  #19: 增加置信度阈值处理 — 低于 reject 阈值时拒绝诊断，
       低于 low 阈值时标记警告，不再无条件匹配规则
"""
from api.schemas.responses import ClassificationResult, DiagnosisReport
from api.config import settings


class DiagnosisEngine:
    """诊断规则引擎

    将 4 个维度的分类结果映射为中医诊断建议文本。
    根据置信度分级处理：
      - probability >= low_confidence_threshold: 正常诊断
      - reject_threshold <= probability < low_threshold: 诊断 + 警告
      - probability < reject_confidence_threshold: 拒绝诊断
    """

    # 从 main_window.py 迁移的完整规则表 (33条)
    DIAGNOSIS_TABLE = {
        ('white', 'crack', 'indentation', 'white'): "舌淡白，白舌苔，有齿痕，有裂纹:\n燥热伤津，阴液亏损，脾虚湿侵，脾失健运，湿邪内侵，精微不能濡养舌体。",
        ('white', 'crack', 'indentation', 'yellow'): "舌淡白，黄舌苔，有齿痕，有裂纹:\n风热表证,或风寒化热入里，热势轻浅,脾虚湿侵，脾失健运，湿邪内侵，精微不能濡养舌体。",
        ('white', 'crack', 'indentation', 'nocoated'): "舌淡白，有齿痕，有裂纹:\n热势轻浅，脾虚湿侵，脾失健运，湿邪内侵，精微不能濡养舌体。",
        ('white', 'crack', 'normal', 'white'): "舌淡白，白舌苔，有裂纹:\n燥热伤津，阴液亏损,血虚不润,血虚不能上荣于活,精微不能濡养舌体。",
        ('white', 'crack', 'normal', 'yellow'): "舌淡白，黄舌苔，有裂纹:\n血虚不润,血虚不能上荣于活,精微不能濡养舌体，风热表证,或风寒化热入里，热势轻浅。",
        ('white', 'crack', 'normal', 'nocoated'): "舌淡白，有裂纹:\n血虚不润,血虚不能上荣于活,精微不能濡养舌体。",
        ('white', 'normal', 'indentation', 'white'): "舌淡白，白舌苔，有齿痕：\n表证、寒证，主脾虚、血虚，水湿内盛证，舌胖大而多齿痕多属脾虚或湿困",
        ('white', 'normal', 'indentation', 'yellow'): "舌淡白，黄舌苔，有齿痕：\n里证，热证主脾虚、血虚，水湿内盛证，舌胖大而多齿痕多属脾虚或湿困",
        ('white', 'normal', 'indentation', 'nocoated'): "舌淡白，有齿痕：\n主脾虚、血虚，水湿内盛证，舌胖大而多齿痕多属脾虚或湿困",
        ('white', 'normal', 'normal', 'white'): "舌淡白，白舌苔：\n血虚，也主表证、寒证",
        ('white', 'normal', 'normal', 'yellow'): "舌淡白，黄舌苔：\n血虚，主里证，热证",
        ('white', 'normal', 'normal', 'nocoated'): "舌淡白：\n血虚",
        ('red', 'normal', 'normal', 'nocoated'): "舌淡红，无舌苔：\n虚热证",
        ('red', 'normal', 'normal', 'white'): "舌淡红，白舌苔：\n心气充足，胃气旺盛，气血调和，常见于正常人或病情轻浅阶段",
        ('red', 'normal', 'normal', 'yellow'): "舌淡红，黄舌苔：虚热证，主里证",
        ('red', 'crack', 'normal', 'nocoated'): "舌淡红，无舌苔，有裂纹：\n虚热证，精血亏虚或阴津耗损，舌体失养，血虚之候，可能为全身营养不良",
        ('red', 'crack', 'normal', 'white'): "舌淡红，白舌苔，有裂纹：\n虚热证，主表证，精血亏虚或阴津耗损，舌体失养，血虚之候",
        ('red', 'crack', 'normal', 'yellow'): "舌淡红，黄舌苔，有裂纹：\n虚热证，风寒化热入里，热势轻浅，精血亏虚或阴津耗损，舌体失养，血虚之候",
        ('red', 'normal', 'indentation', 'yellow'): "舌淡红，黄舌苔，有齿痕:\n气虚证或脾虚证，气血不足，风寒化热入里，热势轻浅。",
        ('red', 'normal', 'indentation', 'nocoated'): "舌淡红，有齿痕:\n气虚证或脾虚证，气血不足。",
        ('red', 'normal', 'indentation', 'white'): "舌淡红，有齿痕:\n气虚证或脾虚证，气血不足。",
        ('red', 'crack', 'indentation', 'yellow'): "舌淡红，黄舌苔，有裂纹，有齿痕:\n气虚证或虚热证，风寒化热入里，热势轻浅，精血亏虚或阴津耗损，舌体失养，气血不足。",
        ('red', 'crack', 'indentation', 'nocoated'): "舌淡红，有裂纹，有齿痕:\n气虚证或虚热证，精血亏虚或阴津耗损，舌体失养，气血不足。",
        ('red', 'crack', 'indentation', 'white'): "舌淡红，有裂纹，有齿痕:\n气虚证或虚热证，精血亏虚或阴津耗损，舌体失养，气血不足。",
        ('crimson', 'crack', 'normal', 'white'): "舌深红，白舌苔，有裂纹:\n热症，热盛伤津，邪热内盛,阴液大伤，或阴虚液损，使舌体失于濡润,舌面萎缩。",
        ('crimson', 'crack', 'normal', 'yellow'): "舌深红，黄舌苔，有裂纹:\n热症，热盛伤津，风寒化热入里，邪热内盛，阴液大伤。或阴虚液损，使舌体失于濡润，舌面萎缩，舌体失养。",
        ('crimson', 'crack', 'normal', 'nocoated'): "舌深红，无舌苔，有裂纹:\n热症，热盛伤津，邪热内盛，阴液大伤，或阴虚液损，使舌体失于濡润，舌面萎缩，阴虚火旺。或热病后期阴液耗损。",
        ('crimson', 'normal', 'indentation', 'nocoated'): "舌深红，无舌苔，有齿痕:\n热症，久病阴虚火旺,或热病后期阴液耗损，水湿内盛证，舌胖大而多齿痕多属脾虚或湿困。",
        ('crimson', 'normal', 'normal', 'nocoated'): "舌深红，无舌苔:\n热症，久病阴虚火旺,或热病后期阴液耗损。",
        ('crimson', 'normal', 'normal', 'yellow'): "舌深红,黄苔:\n热症，温热病热入营血，或脏腑内热炽盛,风热表证,或风寒化热入里，热势轻浅。",
        ('crimson', 'normal', 'indentation', 'white'): "舌深红，白舌苔，有齿痕:\n热症，久病阴虚火旺,或热病后期阴液耗损，水湿内盛证，舌胖大而多齿痕多属脾虚或湿困。",
        ('crimson', 'normal', 'normal', 'white'): "舌深红，白苔:\n热症，温热病热入营血，或脏腑内热炽盛。",
    }

    TASK_CN = {'color': '舌色', 'coated': '苔色', 'crack': '裂纹', 'indent': '齿痕'}

    @classmethod
    def generate(
        cls,
        results: dict[str, ClassificationResult],
        det_result=None,
    ) -> DiagnosisReport:
        """根据 4 维分类结果生成诊断报告

        det_result 为 YOLO 检测结果，用于补充诊断信息。
        置信度融合已在 inference_service 中完成，此处仅做规则匹配。
        """
        # 检查是否需要拒绝诊断
        rejected_tasks = []
        low_confidence_tasks = []

        for task_name, result in results.items():
            if result.probability < settings.reject_confidence_threshold:
                rejected_tasks.append(task_name)
            else:
                # 任务级低置信度阈值：三分类阈值低于二分类（softmax 天然温和）
                low_threshold = settings.task_low_conf_thresholds.get(
                    task_name, settings.low_confidence_threshold
                )
                if result.probability < low_threshold:
                    low_confidence_tasks.append(task_name)

        # 如果有任何维度置信度极低，拒绝输出诊断 (修复审查问题 #19)
        if rejected_tasks:
            task_names = "、".join(cls.TASK_CN.get(t, t) for t in rejected_tasks)
            return DiagnosisReport(
                text=f"诊断不可用：{task_names}识别置信度过低，无法给出可靠诊断建议。请重新拍摄清晰的舌照后再次尝试。",
                warnings=[],
                rejected=True,
            )

        # 正常匹配诊断规则
        key = (
            results['color'].name_raw,
            results['crack'].name_raw,
            results['indent'].name_raw,
            results['coated'].name_raw,
        )
        diagnosis_text = cls.DIAGNOSIS_TABLE.get(key, "暂无匹配的诊断建议")

        # 生成低置信度警告
        warnings = cls._check_low_confidence(results, low_confidence_tasks)

        # 补充 YOLO 检测到的异常信息
        if det_result is not None:
            det_dict = det_result.to_dict() if hasattr(det_result, 'to_dict') else (det_result or {})
            det_classes = set()
            for det in det_dict.get('boxes', det_dict.get('detections', [])):
                cls_name = det.get('class_name', '')
                conf = det.get('confidence', 0)
                if cls_name and conf >= 0.4:
                    det_classes.add(cls_name)
            if '瘀斑' in det_classes:
                warnings.append("检测到舌体瘀斑，提示可能存在血瘀证")
            if '异常苔色' in det_classes:
                warnings.append("检测到异常苔色区域，建议结合临床进一步判别")

        return DiagnosisReport(
            text=diagnosis_text,
            warnings=warnings,
            rejected=False,
        )

    @classmethod
    def _check_low_confidence(
        cls,
        results: dict[str, ClassificationResult],
        low_tasks: list[str] = None,
    ) -> list[str]:
        """检查低置信度任务并生成警告"""
        if low_tasks is None:
            low_tasks = []
            for task_name, result in results.items():
                if result.probability < settings.low_confidence_threshold:
                    low_tasks.append(task_name)

        warnings = []
        for task_name in low_tasks:
            cn_name = cls.TASK_CN.get(task_name, task_name)
            prob = results[task_name].probability
            warnings.append(f"{cn_name}置信度较低（{prob:.0%}），建议人工复核")
        return warnings

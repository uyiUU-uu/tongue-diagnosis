"""Normalize diagnosis labels once for reports, chat and safety checks."""
from api.services.classification import DISPLAY_MAP
from api.services.health_report import _infer_constitution


def raw_feature(task, value):
    """Accept known raw/display labels, never infer positives from substrings."""
    mapping = DISPLAY_MAP[task]
    if isinstance(value, dict):
        raw = value.get("name_raw")
        if isinstance(raw, str) and raw in mapping:
            return raw
        value = value.get("name", "")
    if not isinstance(value, str):
        return ""
    if value in mapping:
        return value
    reverse = {display: raw for raw, display in mapping.items()}
    aliases = {"有裂纹": "crack", "有齿痕": "indentation"}
    candidate = reverse.get(value, aliases.get(value, ""))
    return candidate if candidate in mapping else ""


def normalize_diagnosis(diagnosis):
    if not isinstance(diagnosis, dict):
        return {}
    result = dict(diagnosis)
    for task in DISPLAY_MAP:
        source = diagnosis.get(task, {})
        feature = dict(source) if isinstance(source, dict) else {}
        raw = raw_feature(task, source)
        feature.update(name_raw=raw, name=DISPLAY_MAP[task].get(raw, "未知"))
        result[task] = feature
    raw = [result[task]["name_raw"] for task in DISPLAY_MAP]
    if all(raw) and not result.get("rejected"):
        source_report = result.get("health_report")
        report = dict(source_report) if isinstance(source_report, dict) else {}
        report["constitution"] = _infer_constitution(*raw)
        result["health_report"] = report
    return result


def constitution_type(diagnosis):
    """Use the same rule engine as the structured health report."""
    if not isinstance(diagnosis, dict) or not diagnosis or diagnosis.get("rejected"):
        return "待进一步确认"
    raw = [raw_feature(task, diagnosis.get(task)) for task in DISPLAY_MAP]
    if not all(raw):
        return "待进一步确认"
    return _infer_constitution(*raw)["type"]


def constitution_from_features(color, coated, crack, indent):
    return constitution_type(dict(zip(DISPLAY_MAP, (color, coated, crack, indent))))


def advice_key(constitution):
    """Map report names to existing advice templates explicitly."""
    return {
        "阴虚质": "阴虚火旺", "阴虚倾向": "阴虚火旺", "阴虚火旺": "阴虚火旺",
        "湿热质": "湿热", "偏热体质": "湿热", "湿热证": "湿热",
        "气虚质": "气虚", "气虚证": "气虚", "脾虚湿困": "脾虚湿困",
        "血虚质": "血虚", "血虚证": "血虚", "平和质": "平和", "平和体质": "平和",
    }.get(constitution, "")

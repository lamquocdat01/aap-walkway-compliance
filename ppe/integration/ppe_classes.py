"""
ppe_classes — resolve PPE class ids theo TÊN lớp, không hard-code id.

Lý do: id lớp thay đổi giữa các phiên bản model PPE:
  - yolo26s_PPE_01 (8 lớp, nguồn Roboflow C):
        {0 glove, 1 goggles, 2 helmet, 3 mask, 4 no_glove, 5 no_goggles, 6 no_helmet, 7 no_mask}
  - yolo26s_PPE_04 (12 lớp, PPE-Unified v1 — đồ án/bài báo, mặc định từ v2.6):
        {0 helmet, 1 no_helmet, 2 vest, 3 no_vest, 4 gloves, 5 no_gloves,
         6 goggles, 7 no_goggles, 8 boots, 9 no_boots, 10 mask, 11 no_mask}
Code cũ hard-code 2=helmet / 6=no_helmet → với PPE_04 sẽ coi `vest` là helmet và
`goggles` là no_helmet. Mọi checker PHẢI tra id qua `model.names` (names_dict).

Cách dùng:
    ids = resolve_ppe_ids(model.names)          # {"helmet": 0, "no_helmet": 1, ...}
    conf_by_id = per_class_conf_to_ids(cfg, model.names)
"""

import logging

logger = logging.getLogger(__name__)

HELMET = "helmet"
NO_HELMET = "no_helmet"

# Tên lớp được coi là "đầu người" khi model không thấy helmet (giữ nguyên hành vi cũ).
HEAD_PROXY_NAMES = ["no_helmet", "no_mask", "mask", "goggles", "no_goggles"]

# Ngưỡng per-class mặc định (Sprint v2.3 sweep), khoá theo TÊN lớp.
#   no_helmet: ngưỡng thấp → ưu tiên recall (safety-critical)
#   helmet   : ngưỡng cao  → ưu tiên precision
DEFAULT_PER_CLASS_CONF = {HELMET: 0.30, NO_HELMET: 0.15}


def _norm(name) -> str:
    return str(name).strip().lower()


def resolve_ppe_ids(names_dict) -> dict:
    """
    names_dict: model.names dạng {id: name} (hoặc list).
    Trả về {name_lower: id}. Không raise nếu thiếu lớp — caller tự kiểm tra.
    """
    if names_dict is None:
        return {}
    if isinstance(names_dict, (list, tuple)):
        names_dict = dict(enumerate(names_dict))
    return {_norm(v): int(k) for k, v in names_dict.items()}


def per_class_conf_to_ids(per_class_conf: dict | None, names_dict) -> dict:
    """
    Chuyển per_class_conf có khoá là tên lớp ("helmet") hoặc id (legacy int)
    thành {id: conf} theo names_dict của model đang chạy.

    - Khoá str  → tra id qua names_dict; thiếu lớp → bỏ qua + warning.
    - Khoá int  → giữ nguyên (tương thích config cũ), nhưng cảnh báo nếu id đó
                  không phải helmet/no_helmet trong model hiện tại.
    """
    if not per_class_conf:
        return {}
    name_to_id = resolve_ppe_ids(names_dict)
    id_to_name = {v: k for k, v in name_to_id.items()}
    out: dict = {}
    for key, conf in per_class_conf.items():
        if isinstance(key, str) and not key.lstrip("-").isdigit():
            cid = name_to_id.get(_norm(key))
            if cid is None:
                logger.warning("[ppe_classes] per_class_conf: model không có lớp '%s' — bỏ qua", key)
                continue
            out[cid] = float(conf)
        else:
            cid = int(key)
            if id_to_name and id_to_name.get(cid) not in (HELMET, NO_HELMET):
                logger.warning(
                    "[ppe_classes] per_class_conf dùng id legacy %d (= '%s' trong model hiện tại). "
                    "Nên khai báo theo tên lớp: {'helmet': .., 'no_helmet': ..}",
                    cid, id_to_name.get(cid),
                )
            out[cid] = float(conf)
    return out


def names_signature(names_dict) -> tuple:
    """Khoá cache: đổi model → đổi signature → resolve lại."""
    if names_dict is None:
        return ()
    if isinstance(names_dict, (list, tuple)):
        return tuple(names_dict)
    return tuple(sorted((int(k), str(v)) for k, v in names_dict.items()))

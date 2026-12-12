"""Name-based PPE class id resolution: the same code must work for PPE_01 and PPE_04."""

from ppe.integration.ppe_classes import (
    DEFAULT_PER_CLASS_CONF,
    names_signature,
    per_class_conf_to_ids,
    resolve_ppe_ids,
)

PPE_01 = dict(enumerate(["glove", "goggles", "helmet", "mask", "no_glove", "no_goggles", "no_helmet", "no_mask"]))
PPE_04 = dict(
    enumerate(
        [
            "helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves",
            "goggles", "no_goggles", "boots", "no_boots", "mask", "no_mask",
        ]
    )
)


def test_helmet_ids_differ_between_models():
    assert resolve_ppe_ids(PPE_01)["helmet"] == 2
    assert resolve_ppe_ids(PPE_01)["no_helmet"] == 6
    assert resolve_ppe_ids(PPE_04)["helmet"] == 0
    assert resolve_ppe_ids(PPE_04)["no_helmet"] == 1


def test_legacy_ids_point_to_other_classes_in_ppe04():
    ids = resolve_ppe_ids(PPE_04)
    assert ids["vest"] == 2
    assert ids["goggles"] == 6


def test_names_can_be_a_list_and_are_normalised():
    assert resolve_ppe_ids([" Helmet ", "NO_HELMET"]) == {"helmet": 0, "no_helmet": 1}
    assert resolve_ppe_ids(None) == {}


def test_thresholds_follow_the_class_name():
    assert per_class_conf_to_ids(DEFAULT_PER_CLASS_CONF, PPE_01) == {2: 0.30, 6: 0.15}
    assert per_class_conf_to_ids(DEFAULT_PER_CLASS_CONF, PPE_04) == {0: 0.30, 1: 0.15}


def test_unknown_class_is_skipped_and_legacy_int_key_is_kept():
    assert per_class_conf_to_ids({"hairnet": 0.5}, PPE_04) == {}
    assert per_class_conf_to_ids({2: 0.4}, PPE_04) == {2: 0.4}


def test_signature_changes_with_the_model():
    assert names_signature(PPE_01) != names_signature(PPE_04)
    assert names_signature(None) == ()

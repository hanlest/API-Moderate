from openmoderate.explain_es import category_reason_es, label_reason_es_detailed, moderation_summary_es
from openmoderate.result import Label


def test_label_reason_es_detailed_with_match():
    label = Label(
        "weapons",
        0.82,
        parent="violence",
        threshold=0.55,
        matched_prompt_en="a photo of a gun",
        matched_prompt_es="foto de un arma de fuego",
        contrast_prompt_en="a photo of a landscape or nature scene",
        contrast_prompt_es="foto de un paisaje o naturaleza",
        contrast_kind="safe",
    )
    text = label_reason_es_detailed(label)
    assert "arma de fuego" in text
    assert "paisaje" in text
    assert "82.0%" in text


def test_moderation_summary_es_safe():
    s = moderation_summary_es(is_safe=True, violation_labels=[])
    assert "No se detectó" in s


def test_moderation_summary_es_unsafe():
    label = Label(
        "suggestive",
        0.9,
        threshold=0.75,
        matched_prompt_es="pose erótica o provocativa",
        contrast_prompt_es="personas bailando en fiesta o concierto",
        contrast_kind="safe",
    )
    s = moderation_summary_es(is_safe=False, violation_labels=[label])
    assert "suggestive" in s
    assert "provocativa" in s


def test_to_dict_has_match_and_reason(fake_engine):
    from conftest import solid

    from openmoderate import Moderator

    d = Moderator(engine=fake_engine).analyze(solid((255, 0, 0))).to_dict()
    assert "summary_es" in d
    v = d["violations"][0]
    assert "reason_es" in v
    assert v["match"]["matched_prompt_en"] == "a photo of a gun"
    assert "arma" in v["match"]["matched_prompt_es"]
    assert category_reason_es("weapons")
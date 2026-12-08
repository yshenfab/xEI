from perception.offline_object_modeling.contour_review import _HTML


def test_manual_contour_dialog_has_no_automatic_candidate_controls():
    assert "请手工标记物体外轮廓" in _HTML
    assert "开始标记当前视图" in _HTML
    assert "系统不会生成或预填任何自动轮廓" in _HTML
    assert "自动候选" not in _HTML
    assert "candidateList" not in _HTML

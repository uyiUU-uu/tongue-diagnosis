"""Triage must describe annotation differences without choosing a true label."""
from scripts.triage_data_conflicts import classify_boxes


def test_empty_annotation_and_class_disagreement_are_high_priority():
    assert classify_boxes([[],[(1.,.5,.5,.2,.2)]])==('empty_vs_nonempty',1)
    assert classify_boxes([[(0.,.5,.5,.2,.2)],[(1.,.5,.5,.2,.2)]])==('different_class_sets',1)


def test_counts_and_geometric_differences_remain_distinct():
    one=[(1.,.5,.5,.2,.2)]
    assert classify_boxes([one,one+[(1.,.2,.2,.1,.1)]])==('different_box_counts',1)
    assert classify_boxes([one,[(1.,.4,.5,.2,.2)]])==('different_box_coordinates',2)


def test_tiny_float_differences_do_not_masquerade_as_semantic_conflicts():
    assert classify_boxes([[(1.,.5,.5,.2,.2)],[(1.,.50000001,.5,.2,.2)]])==('coordinates_differ_below_1e-6',3)

"""Coordinate sanity checks against a bounding box.

Layer: computation.

Will return inside / outside masks (missing coordinates in neither) and a
count summary where ``inside + outside + missing == total``.

Absorbs: ``inside_bbox_mask``, ``outside_bbox_mask``,
``single_bbox_inside`` and ``count_outside_bogota`` (geo).
"""

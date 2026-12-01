"""Shared plumbing for every static chart.

Layer: rendering (private).

Will create or reuse figure and axes, apply the theme in a scoped
``rc_context``, draw titles and subtitles, resolve palettes, build legends,
and finish the figure (layout, optional display).
"""

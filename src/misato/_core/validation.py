"""Input validation shared by every public function.

Layer: core.

Will check that columns exist (with did-you-mean suggestions), that they
have the expected kind, that mutually exclusive arguments are not combined,
and that there are enough rows to compute something meaningful.
"""

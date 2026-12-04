"""Boolean functions: identity, truth tables, enumeration.

The canonical truth-table type and the `explicit` inline-set loader, plus the FWHT
spectrum, the metric registry, the filters (`non_constant`/`triggerless_row_false`/
`essentially_n_ary`/`p_equivalence`), the stratified sampler, and the large `.npy`
set path. The metric accessor (`metric`) is live.
"""
from cmt.trigger_logic.core import (
    TruthTable,
    is_all_false_truth_table,
    load_function_set,
    load_npy_set,
    presence_row_key,
    sample_function_set,
    str_from_int,
    int_from_str,
)
from cmt.trigger_logic.enumerators import enumerate_all, enumerate_explicit
from cmt.trigger_logic.bulk import bulk_canonicalize, enumerate_bulk_canonical
from cmt.trigger_logic.filters import DEFAULT_FILTERS, FILTERS, apply_filters
from cmt.trigger_logic.families import function_family
from cmt.trigger_logic.metrics import (
    automorphism_group,
    metric,
    metric_provenance,
    scalar_metric_names,
    variable_orbits,
)
from cmt.trigger_logic.sampling import (
    BOUNDED_CONSTRUCTOR,
    MCMC,
    RANDOM_SAMPLE_VERIFY,
    TRUE_CONSTRUCTOR,
    Constraint,
    JointStratum,
    Stratum,
    dispatch_strategy,
    joint_stratified_sample,
    stratified_sample,
)

__all__ = [
    "TruthTable",
    "is_all_false_truth_table",
    "load_function_set",
    "load_npy_set",
    "presence_row_key",
    "sample_function_set",
    "metric",
    "scalar_metric_names",
    "automorphism_group",
    "variable_orbits",
    "str_from_int",
    "int_from_str",
    "enumerate_all",
    "enumerate_explicit",
    "bulk_canonicalize",
    "enumerate_bulk_canonical",
    "stratified_sample",
    "Stratum",
    "Constraint",
    "JointStratum",
    "joint_stratified_sample",
    "dispatch_strategy",
    "TRUE_CONSTRUCTOR",
    "BOUNDED_CONSTRUCTOR",
    "RANDOM_SAMPLE_VERIFY",
    "MCMC",
    "metric_provenance",
    "DEFAULT_FILTERS",
    "FILTERS",
    "apply_filters",
    "function_family",
]

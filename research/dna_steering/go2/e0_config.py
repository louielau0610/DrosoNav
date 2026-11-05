"""E0 method specifications; importable without Torch."""
METHODS = {
    'functional_original': ('functional_memory', 'single', True),
    'functional_repaired': ('functional_memory', 'self', False),
    'generic_repaired': ('generic_memory', 'self', False),
    'functional_ff': ('functional_state', 'self', False),
    'generic_ff': ('generic_state', 'self', False),
    'generic_gru': ('gru', 'self', False),
    'functional_sequence_labels': ('functional_memory', 'self', True),
    'functional_forced_history': ('functional_memory', 'forced', False),
    'functional_compute_matched': ('functional_memory', 'single', True),
}
CORE_METHODS = list(METHODS)[:6]

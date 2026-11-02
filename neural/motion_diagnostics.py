"""Observational command attribution; never changes actuator commands."""
def motion_diagnostics(info, final_v, final_omega, recurrence_mode, ablation_mode):
    moving = abs(final_v) > 1e-6
    rotating = abs(final_omega) > 1e-6
    reasons = []
    if info.get('active') and info.get('reason') not in ('inactive', 'disabled', 'clear'):
        reasons.append('rear_guard:' + str(info.get('reason')))
    if info.get('corridor_override'):
        reasons.append('recovery:' + str(info.get('recovery_stop_reason')))
    if not moving and not rotating and not reasons:
        reasons.append('upstream_zero_command')
    return dict(final_v=final_v, final_omega=final_omega,
                motion_state='translation' if moving else 'rotation_only' if rotating else 'stopped',
                linear_blocked=not moving,
                stop_reasons=reasons if not moving and not rotating else [],
                linear_stop_reasons=reasons if not moving else [],
                limiting_reasons=reasons if moving or rotating else [],
                command_owner='scoped_recovery' if info.get('corridor_override') else 'legacy_detour' if info.get('detour_t', 0)>0 else 'ordinary_navigation',
                recurrence_mode=recurrence_mode, ablation_mode=ablation_mode,
                zero_command_with_residual_motion=not moving and not rotating and info.get('measured_planar_speed',0)>.03)

# Phase 3 integration

The ACT inference node is deliberately observation-only and publishes `/learned_qdot_raw` plus uncertainty. It never writes `/robot_qdot_cmd`. Keep the UR driver disabled for Steps 5 and first verify timestamps, latency, output bounds, and watchdog behavior.

Do not reuse `gello_ur_safety_controller` unchanged for ACT. It computes a GELLO position-tracking command and therefore has the wrong input semantics. Retain the UR driver's watchdog and limits, and add a dedicated learned safety controller between `/learned_qdot_raw` and `/robot_qdot_cmd` before physical motion.

The logger now drops camera frames when required robot state is unavailable or stale, instead of writing NaN `q_robot_*`. For GELLO demonstrations set `require_gello: true`; for ACT deployment logging set it false. Robot state remains required in both modes.

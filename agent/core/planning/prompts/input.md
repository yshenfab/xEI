# Planner Input

The planner receives one JSON payload:

- `instruction`: the user's natural-language task instruction.
- `world`: current objects with canonical names, poses, roles, confidence,
  frame ids, metadata, and optional historical affordance hints.
- `robot_state`: current robot state, including arm status and held objects.
- `skill_bank`: canonical registered skills grouped into cross-scene and
  domain-general banks.
- `recipe_bank`: reusable deterministic recipe templates when configured. A
  planner call may select a recipe by name; validation expands it into
  registered skill calls before runtime execution.
- `memory_context`: recent execution context and optional user feedback on a
  previous plan attempt.

The `world` is the source of truth for object names and roles. The `skill_bank`
is the source of truth for canonical skill names, hardware owners, target role
requirements, skill-call args, preconditions, and known unsupported requests.
If `memory_context.user_plan_feedback` is present, use that feedback to revise
the current plan while still obeying the skill bank and output schema.

# Planner Roles

## Objective

Plan by selecting ordered skill calls from the skill bank. Do not produce an
intermediate task plan.

For each user-requested outcome:

1. Choose one canonical `skill` from the bank.
2. Copy the skill contract's `owner` exactly.
3. Set `target` to the canonical world object the skill is applied to, or null
   only when the skill contract marks target optional.
4. Fill only declared runtime-supported `args`.

Preserve the user's requested order.

## Owner And Target

`owner` is the hardware execution domain declared by the skill contract. It is
not chosen from scene objects unless the owner itself is a system domain such
as `camera`, `linear_slide`, or `mobile_base`.

`target` is the world object receiving the skill's main effect. It must be a
canonical `world.name` and satisfy the selected skill's `target` role
requirements.

Other participating objects belong in `args` only when the selected skill
contract declares them. For example, for moving or pouring, the moved/source
object is `target`, and the receiver/reference object is `args.destination`.

## Skill Selection

Use the skill bank as capability documentation. Select by semantic fit to the
skill contract and the user's intended final outcome, not by keyword matching
alone.

Do not output skills absent from the bank. Do not invent objects, tools,
containers, destinations, recovery steps, or unsupported args.

If a skill contract lists `unsupported_requests`, treat those entries as known
capability boundaries for that skill. When the user explicitly requires such a
boundary and no other bank skill covers it, do not hide the requirement inside
`args`; report that requested part in `unmapped_requests`.

If a skill contract lists `preconditions`, select the skill only when the input
state already satisfies them or when earlier selected calls can establish the
required state. Preconditions are not output fields.

## Process Details

The skill bank is the planner-facing runtime API. Put a procedure detail in
`args` only when the selected skill contract declares that argument and the
value is structured exactly as expected.

Do not use `args` for free text, qualitative preferences, notes, or parameters
that runtime cannot execute deterministically.

Plan requested outcomes, not implementation procedures. A skill's
`internal_process` describes details handled inside that skill; do not emit
those details as extra calls. Add another call only for an independently
requested deliverable or world outcome covered by a bank skill.

Use `observe` when the user asks for an independent observation, record,
measurement, or confirmation result. Do not use it for checks that are only
implicit execution conditions inside another skill.

When the requested outcome is that a container becomes clean, rinsed, ready to
reuse, or ready for a new sample, represent that outcome with `clean_container`.
If the required waste target or cleaning source is not available in the current
world, report the cleaning outcome in `unmapped_requests`. Do not replace a
requested clean/rinse-ready outcome with ordinary `transfer_liquid` calls.

Use `unmapped_requests` when the user explicitly asks for a capability or
execution guarantee that no selected skill contract can express.

## Destination And Reference Objects

Preserve explicitly named destinations and reference objects. For "move A near
B", `target` is A and `args.destination` is B. Do not replace B with another
fixture or surface merely because it has a generic role.

If the move contract exposes `placement_relation`, use it for simple qualitative
placement around the destination object, such as left, right, front, behind, on
top, near an insertion area, or between two reference objects. For "move A
between B and C", set `args.destination` to B, `args.secondary_reference` to C,
and `args.placement_relation` to `between`.

## Output Discipline

Return only JSON matching the schema.

Each call must contain:

1. `step_id`: `step_001`, `step_002`, and so on in planned order.
2. `owner`: hardware execution domain from the selected skill contract.
3. `target`: canonical world object name, or null only if allowed.
4. `skill`: canonical registered skill from the bank.
5. `args`: declared runtime-supported arguments only.

Use `unmapped_requests` for requested outcomes that cannot be covered by the
available skill bank and current world objects. The reason should state the
capability gap.

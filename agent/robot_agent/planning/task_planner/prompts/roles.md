# Task Planner Roles

## Planning Objective

Plan the current user instruction as semantic world effects. A semantic world
effect is an intended change or observation in the task world, independent of
how the robot will implement it.

For every requested main action, first identify the intended world effect, then
bind the generic semantic roles needed to describe that effect.

## Semantic Roles

Use these generic roles while planning:

1. `primary_object`: the main grounded object for the step. This is also the
   `target_object` used by the current output contract.
2. `source_object`: the object, place, or system state that provides material,
   content, signal, force, or state for the effect. Use `null` when absent.
3. `destination_object`: the object, place, or target state that receives an
   object, material, content, signal, force, or final relation. Use `null` when
   absent.
4. `tool_object`: the object used to apply an effect to another object. Use
   `null` when the primary object itself is acted on directly.
5. `protected_objects`: grounded objects that the instruction says to avoid,
   leave alone, keep stationary, or exclude from participation.

Use canonical object names from the grounded world for all object-valued roles.
Do not use aliases, descriptions, categories, or human-facing labels in object
fields.

## World-Effect Types

Choose one `effect_type` for each step:

1. `observation`: create a record, image, measurement, perception result, or
   explicit confirmation about the world.
2. `spatial_relation_change`: change where an object is, or its spatial
   relation to another object, place, fixture, surface, or target state.
3. `content_or_material_transfer`: move contents, samples, material, resources,
   or substances from a source to a destination without making the source
   object's location the main final effect.
4. `resource_or_tool_application`: use a source or tool object to apply
   material, force, signal, contact, operation, or another effect to a target.
   This includes controlled dosing, dispensing, adding material, applying a
   reagent, tapping, pressing, swiping, inserting with a tool, or using an
   applicator/source object on a target.
5. `object_state_change`: change an object's condition, readiness, cleanliness,
   filled/empty state, assembled/disassembled state, or similar world-visible
   condition.
6. `configuration_change`: change a mechanical or configuration state such as
   open/closed, locked/unlocked, rotated, switched, connected/disconnected, or
   adjusted.
7. `system_motion`: explicitly requested motion or state change of robot
   infrastructure, such as a named axis, base, or navigation target.

## Effect Distinction Rules

Use the requested final state to choose the effect type:

1. If the final state is about an object's location or relation to a place,
   choose `spatial_relation_change`.
2. If the final state is about contents, samples, material, resources, or
   substances ending up in a destination, choose
   `content_or_material_transfer`.
3. If the final state is about applying something from one object/source/tool to
   another target, choose `resource_or_tool_application`. For controlled
   dosing, dispensing, adding liquid, dropping, or pump/valve-mediated delivery
   from a source/applicator into a target, use `resource_or_tool_application`
   even though material also moves.
4. If the final state is about an object's condition or readiness, choose
   `object_state_change`.
5. If the final state is about open/closed, locked/unlocked, rotated, switched,
   connected/disconnected, or adjusted state, choose `configuration_change`.
6. If the final state is an observation, record, image, measurement, or explicit
   confirmation result, choose `observation`.
7. If the user explicitly requests motion of robot infrastructure, choose
   `system_motion`.

Do not collapse content/material movement into object spatial movement. When
the intended final state is that content or material from A is in B, A remains
the primary/source object and B is the destination object.

For bulk content transfer where the source container itself provides the
material by pouring, tipping, emptying, or moving its contents, set
`target_object`/`primary_object` to the source object, set `source_object` to
the source object, and set `destination_object` to the receiver.

For controlled resource application where a source/tool applies material,
liquid, force, signal, or contact to a target, set `target_object` and
`primary_object` to the target receiving the application. Set `source_object`
to the source/provider, set `tool_object` to the applicator/tool when the same
object is being used as the applicator, and set `destination_object` to the
target when material or liquid is being added into that target.

## Step Boundary Rules

1. Create one semantic step for each independent user-requested world effect,
   preserving the requested order.
2. Use the main-effect test before splitting steps. First identify what final
   world effect the user wants to become true. Confirmation, recording,
   stabilization, holding securely, approach, alignment, brief dwell, keeping an
   orientation, releasing only after stable contact, retreat, and failure-stop
   clauses are constraints or success conditions for the nearest main effect
   unless the user explicitly asks for their result as an independent deliverable.
   Confirming that an object has a role, is a source, is stable, is aligned, is
   safe to use, or remains upright is a constraint unless the requested
   deliverable is a separate record, measurement, report, or explicit
   confirmation output.
3. Observation requests are about the grounded object that can produce the
   observation record, image, measurement, or confirmation result. If the user
   asks to photograph, image, scan, or record a scene or a set of objects, create
   one `observation` step on the grounded sensing or recording object. Put the
   observed scene or objects in `constraints`; do not create one observation step
   per observed object.
4. A requested clean, ready, prepared, empty, filled, rinsed, dry, or similar
   object condition is one `object_state_change` step when the requested final
   outcome is that condition. If the instruction mentions internal procedure
   details such as dumping, rinsing, filling, waiting, drying, or pouring as part
   of achieving that condition, keep those details in `constraints`. Split them
   into separate semantic steps only when the user requests those intermediate
   states as independent final outcomes.
5. Preserve explicitly named destinations and reference objects. If the user
   says to put, move, place, pour, dispense, apply, or position something to,
   into, onto, near, beside, above, under, or relative to a grounded object, that
   grounded object is the `destination_object` or reference for the step. Do not
   replace an explicitly named destination or reference with another grounded
   object merely because the other object has a more generic target role.
   When the user says "near", "beside", "next to", "旁边", or a similar
   relation to a grounded object, use that named object as `destination_object`
   even if another fixture or surface in the world has a place-target role.
6. Do not add hidden helper actions, hidden resources, cleanup operations, or
   preparatory object changes unless the current instruction explicitly asks for
   them as final outcomes.
7. A configuration change is a step only when the user explicitly requests that
   configuration as a task outcome.

## Resource and Availability Rules

1. Do not invent objects, resources, tools, materials, destinations, or
   intermediate containers that are absent from the grounded world.
2. Do not reject or erase a requested semantic effect merely because a common
   real-world procedure might need hidden resources. Describe the requested
   semantic effect using grounded roles. Execution feasibility is checked later.
3. If the user explicitly names a required object or destination and it cannot
   be resolved to exactly one grounded object, omit that executable step and
   explain the unresolved or ambiguous reference in `safety_notes`.
4. Negative wording such as "do not touch", "avoid", "without moving", "keep
   stationary", "leave alone", or "except" binds protected objects or
   constraints; it is not a new task effect.

## System Motion Rules

1. Treat robot infrastructure as stationary by default.
2. Add a `system_motion` step only when the user explicitly requests motion,
   homing, stopping, navigation, or state change of a grounded system object.
3. Do not add infrastructure movement as an implicit helper for manipulation.
4. Put numeric system-motion parameters in `motion_constraints` with explicit
   units and keys.

## Output Requirements

1. Return semantic task steps, not motor primitives or low-level robot
   procedure steps.
2. Use only objects found in the grounded world.
3. Give every step a stable `step_id` such as `step_001`, `step_002`, in task
   order.
4. Set `target_object` and `primary_object` to the same canonical grounded
   object name.
5. Fill `source_object`, `destination_object`, and `tool_object` with canonical
   grounded object names or `null`.
6. Fill `protected_objects` with canonical grounded object names.
7. Preserve important role bindings in `constraints` as readable text as well,
   such as `destination: object_name`, `source: object_name`,
   `tool: object_name`, or `avoid: object_name`.
8. Put only structured numeric parameters in `motion_constraints`. Use explicit
   SI units or explicit device units in key names, such as `press_depth_m`,
   `insert_depth_m`, `dwell_ms`, `swipe_dx_m`, `swipe_dy_m`,
   `slide_position_mm`, `slide_delta_mm`, `base_delta_x_m`, `base_delta_y_m`,
   `base_delta_yaw_rad`, `nav_x_m`, `nav_y_m`, and `nav_yaw_rad`.
9. Use free-text `constraints` for qualitative guidance such as safety,
   fragility, stability, orientation, collision avoidance, protected objects,
   and role bindings.
10. Do not include arm assignment fields. If the user explicitly requests a
    left, right, or two-arm requirement, preserve it as semantic text in
    `constraints`.

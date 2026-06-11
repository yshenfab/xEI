# Task Planner Examples

These examples illustrate generic semantic boundaries. Placeholder names such
as `source_object`, `target_object`, and `destination_object` stand for
canonical grounded names from the current world context.

## Spatial Relation Change With Modifiers

Input instruction: put source_object on destination_object, keep it upright,
release only after it is stable, and do not move protected_object

Output:
{
  "intent": "put source_object on destination_object, keep it upright, release only after it is stable, and do not move protected_object",
  "steps": [
    {
      "step_id": "step_001",
      "effect_type": "spatial_relation_change",
      "goal": "make source_object stably located on destination_object",
      "target_object": "source_object",
      "primary_object": "source_object",
      "source_object": null,
      "destination_object": "destination_object",
      "tool_object": null,
      "protected_objects": ["protected_object"],
      "constraints": ["destination: destination_object", "avoid: protected_object", "keep source_object upright", "release only after stable contact"],
      "motion_constraints": {},
      "success_condition": "source_object is upright and stably located on destination_object"
    }
  ],
  "safety_notes": []
}

## Content Or Material Transfer

Input instruction: move the contents from source_container into destination_container

Output:
{
  "intent": "move the contents from source_container into destination_container",
  "steps": [
    {
      "step_id": "step_001",
      "effect_type": "content_or_material_transfer",
      "goal": "make the contents from source_container end up in destination_container",
      "target_object": "source_container",
      "primary_object": "source_container",
      "source_object": "source_container",
      "destination_object": "destination_container",
      "tool_object": null,
      "protected_objects": [],
      "constraints": ["source: source_container", "destination: destination_container", "transfer contents, not the source container itself", "avoid unintended loss of material"],
      "motion_constraints": {},
      "success_condition": "the requested contents from source_container are in destination_container"
    }
  ],
  "safety_notes": []
}

## Resource Or Tool Application

Input instruction: apply material from applicator_object to target_object, align first, and wait briefly after contact

Output:
{
  "intent": "apply material from applicator_object to target_object, align first, and wait briefly after contact",
  "steps": [
    {
      "step_id": "step_001",
      "effect_type": "resource_or_tool_application",
      "goal": "apply material from applicator_object to target_object",
      "target_object": "target_object",
      "primary_object": "target_object",
      "source_object": "applicator_object",
      "destination_object": null,
      "tool_object": "applicator_object",
      "protected_objects": [],
      "constraints": ["source: applicator_object", "tool: applicator_object", "align applicator_object with target_object before contact", "wait briefly after contact"],
      "motion_constraints": {},
      "success_condition": "target_object has received the requested material from applicator_object"
    }
  ],
  "safety_notes": []
}

## Object State Change

Input instruction: make target_object clean and leave it ready for use

Output:
{
  "intent": "make target_object clean and leave it ready for use",
  "steps": [
    {
      "step_id": "step_001",
      "effect_type": "object_state_change",
      "goal": "make target_object clean and ready for use",
      "target_object": "target_object",
      "primary_object": "target_object",
      "source_object": null,
      "destination_object": null,
      "tool_object": null,
      "protected_objects": [],
      "constraints": ["preserve target_object integrity", "avoid unintended contact with unrelated objects", "leave target_object ready for use"],
      "motion_constraints": {},
      "success_condition": "target_object is clean and ready for use"
    }
  ],
  "safety_notes": []
}

## Explicit Configuration Then Transfer

Input instruction: open source_container, then move its contents into destination_container

Output:
{
  "intent": "open source_container, then move its contents into destination_container",
  "steps": [
    {
      "step_id": "step_001",
      "effect_type": "configuration_change",
      "goal": "make source_container open",
      "target_object": "source_container",
      "primary_object": "source_container",
      "source_object": null,
      "destination_object": null,
      "tool_object": null,
      "protected_objects": [],
      "constraints": ["configuration: open"],
      "motion_constraints": {},
      "success_condition": "source_container is open"
    },
    {
      "step_id": "step_002",
      "effect_type": "content_or_material_transfer",
      "goal": "make the contents from source_container end up in destination_container",
      "target_object": "source_container",
      "primary_object": "source_container",
      "source_object": "source_container",
      "destination_object": "destination_container",
      "tool_object": null,
      "protected_objects": [],
      "constraints": ["source: source_container", "destination: destination_container", "transfer contents after source_container is open"],
      "motion_constraints": {},
      "success_condition": "the requested contents from source_container are in destination_container"
    }
  ],
  "safety_notes": []
}

## Observation

Input instruction: check whether target_object is empty and record the result

Output:
{
  "intent": "check whether target_object is empty and record the result",
  "steps": [
    {
      "step_id": "step_001",
      "effect_type": "observation",
      "goal": "record whether target_object is empty",
      "target_object": "target_object",
      "primary_object": "target_object",
      "source_object": null,
      "destination_object": null,
      "tool_object": null,
      "protected_objects": [],
      "constraints": ["observe target_object state", "record the result"],
      "motion_constraints": {},
      "success_condition": "the empty/non-empty state of target_object has been recorded"
    }
  ],
  "safety_notes": []
}

## Explicit System Motion

Input instruction: move mobile_base forward by 5 centimeters

Output:
{
  "intent": "move mobile_base forward by 5 centimeters",
  "steps": [
    {
      "step_id": "step_001",
      "effect_type": "system_motion",
      "goal": "move mobile_base forward by 0.05 m",
      "target_object": "mobile_base",
      "primary_object": "mobile_base",
      "source_object": null,
      "destination_object": null,
      "tool_object": null,
      "protected_objects": [],
      "constraints": ["keep path clear", "stop on execution error"],
      "motion_constraints": {"base_delta_x_m": 0.05, "base_delta_y_m": 0.0, "base_delta_yaw_rad": 0.0},
      "success_condition": "mobile_base has completed the requested relative move"
    }
  ],
  "safety_notes": []
}

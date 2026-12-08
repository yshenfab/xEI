# Planner Examples

These examples use generic object names. They illustrate the call interface,
not object-specific rules.

## Move Object

Input instruction: put movable_container near rack_object

Output:
{
  "intent": "place movable_container near rack_object",
  "calls": [
    {
      "step_id": "step_001",
      "owner": "arm",
      "target": "movable_container",
      "skill": "move_object",
      "args": {"destination": "rack_object"}
    }
  ],
  "unmapped_requests": [],
  "safety_notes": []
}

## Move Object With Spatial Relation

Input instruction: put movable_container between rack_object and beaker_object

Output:
{
  "intent": "place movable_container between rack_object and beaker_object",
  "calls": [
    {
      "step_id": "step_001",
      "owner": "arm",
      "target": "movable_container",
      "skill": "move_object",
      "args": {
        "destination": "rack_object",
        "secondary_reference": "beaker_object",
        "placement_relation": "between"
      }
    }
  ],
  "unmapped_requests": [],
  "safety_notes": []
}

## Clean Container

Input instruction: clean container_object using waste_container_object and
cleaning_solution_object

Output:
{
  "intent": "make container_object clean",
  "calls": [
    {
      "step_id": "step_001",
      "owner": "arm",
      "target": "container_object",
      "skill": "clean_container",
      "args": {
        "waste": "waste_container_object",
        "cleaning_source": "cleaning_solution_object"
      }
    }
  ],
  "unmapped_requests": [],
  "safety_notes": []
}

## Liquid Transfer By Pouring

Input instruction: pour from reagent_container into receiving_container

Output:
{
  "intent": "move liquid from reagent_container to receiving_container",
  "calls": [
    {
      "step_id": "step_001",
      "owner": "arm",
      "target": "reagent_container",
      "skill": "transfer_liquid",
      "args": {"destination": "receiving_container"}
    }
  ],
  "unmapped_requests": [],
  "safety_notes": []
}

## Clean Container Without Resources

Input instruction: clean container_object

Output:
{
  "intent": "make container_object clean",
  "calls": [],
  "unmapped_requests": [
    {
      "step_id": "step_001",
      "request": "clean container_object",
      "reason": "The clean_container recipe requires declared waste and cleaning_source objects, but the current world does not provide them.",
      "required_capability": "container cleaning with waste target and cleaning solution source",
      "candidate_objects": ["container_object"],
      "attempted_skill": "clean_container recipe"
    }
  ],
  "safety_notes": []
}

## Liquid Transfer By Controlled Addition

Input instruction: use dropper_object to add liquid to receiving_container,
then dwell for 500 ms

Output:
{
  "intent": "move liquid from dropper_object to receiving_container",
  "calls": [
    {
      "step_id": "step_001",
      "owner": "arm",
      "target": "dropper_object",
      "skill": "transfer_liquid",
      "args": {"destination": "receiving_container", "transfer_method": "dropwise", "dwell_ms": 500}
    }
  ],
  "unmapped_requests": [],
  "safety_notes": []
}

## Observation Then Action

Input instruction: photograph the scene, then move movable_container to
rack_object

Output:
{
  "intent": "record the scene and move movable_container",
  "calls": [
    {
      "step_id": "step_001",
      "owner": "camera",
      "target": null,
      "skill": "observe",
      "args": {}
    },
    {
      "step_id": "step_002",
      "owner": "arm",
      "target": "movable_container",
      "skill": "move_object",
      "args": {"destination": "rack_object"}
    }
  ],
  "unmapped_requests": [],
  "safety_notes": []
}

## Explicit Confirmation Then Transfer

Input instruction: confirm reagent_container is a liquid source, then pour it
into receiving_container

Output:
{
  "intent": "confirm reagent_container and move liquid to receiving_container",
  "calls": [
    {
      "step_id": "step_001",
      "owner": "camera",
      "target": "reagent_container",
      "skill": "observe",
      "args": {}
    },
    {
      "step_id": "step_002",
      "owner": "arm",
      "target": "reagent_container",
      "skill": "transfer_liquid",
      "args": {"destination": "receiving_container"}
    }
  ],
  "unmapped_requests": [],
  "safety_notes": []
}

## Unsupported Hard Constraint

Input instruction: open configurable_container by 90 degrees with torque
limiting and stop if its pose becomes abnormal

Output:
{
  "intent": "open configurable_container with torque and pose guarantees",
  "calls": [],
  "unmapped_requests": [
    {
      "step_id": "step_001",
      "request": "open configurable_container by 90 degrees with torque limiting and abnormal-pose stop",
      "reason": "twist_control can express rotation angle, but no selected skill contract can express torque limiting or abnormal-pose stop guarantees.",
      "required_capability": "torque-limited configuration change with pose anomaly stop",
      "candidate_objects": ["configurable_container"],
      "attempted_skill": "twist_control"
    }
  ],
  "safety_notes": []
}

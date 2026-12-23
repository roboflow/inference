"""Project compiled V2 workloads onto the server's shared discovery fields."""

from collections import Counter

from roboflow_workflows.execution_engine.entities.workload import (
    Discovery,
    DiscoveryProblemCode,
    ModelMetadataProvider,
)
from roboflow_workflows.execution_engine.introspection.workload_entities import (
    GraphEdge,
    StepMetadata,
    WorkflowSummary,
)
from roboflow_workflows.execution_engine.v1.introspection.workload import (
    add_resource_identity_problems,
    build_models_inventory,
)
from roboflow_workflows.prototypes.block import (
    DependentResource,
    ModelRequiredAction,
    roboflow_platform_model,
    roboflow_platform_project,
    third_party_model,
)
from roboflow_workflows.v2.engine.introspection import (
    discover_connections,
    discover_workload,
)
from roboflow_workflows.v2.engine.plan import CompiledWorkflow

from inference_server.workflows.workload import V2GraphNode, V2Workload


def _resources(discovery, *, node_id):
    # The native report retains constructor bindings and arbitrary plugin facts.
    # Only the three portable categories participate in the common inventory.
    items = []
    for resource in discovery.items:
        identifier = resource.identifier
        if resource.resource_type == "model":
            items.append(roboflow_platform_model(identifier))
        elif resource.resource_type == "roboflow_platform_model":
            items.append(
                roboflow_platform_model(
                    identifier, required_action=ModelRequiredAction.ACCESS
                )
            )
        elif resource.resource_type == "third_party_model":
            items.append(
                third_party_model(
                    provider=resource.details.get("provider", ""), model_id=identifier
                )
            )
        elif resource.resource_type == "roboflow_platform_project":
            items.append(roboflow_platform_project(identifier))

    # Recompute identity diagnostics using portable field names (model_id,
    # project_url, provider) so the inventory does not double-count them.
    reasons = [
        problem.model_copy(update={"details": {**problem.details, "node_id": node_id}})
        for problem in discovery.unknown_reasons
        if problem.code
        not in (
            DiscoveryProblemCode.INVALID_RESOURCE_IDENTIFIER,
            DiscoveryProblemCode.UNRESOLVED_SELECTOR,
        )
    ]
    portable = Discovery[DependentResource](
        items=items, complete=not reasons, unknown_reasons=reasons
    )
    result = add_resource_identity_problems(portable, step_selector=node_id)
    return result


def _step_metadata(step, *, declaration, node_id):
    invocation = len(step.invocation_layout.axes)
    input_depth = max(
        [invocation, *(len(binding.source_layout.axes) for binding in step.bindings)]
    )
    output_depth = max(
        (len(output.layout.axes) for output in step.outputs.values()),
        default=invocation,
    )
    result = StepMetadata(
        node_id=node_id,
        block_type=step.block_type,
        input_dimensionality=input_depth,
        output_dimensionality=output_depth,
        accepts_batch_input=step.spec.accepts_batches,
        resources=_resources(declaration.resources, node_id=node_id),
        operations=declaration.operations,
        restrictions=declaration.restrictions,
    )
    return result


def describe_plan(
    plan: CompiledWorkflow, *, provider: ModelMetadataProvider
) -> V2Workload:
    """Describe the compiled graph and resolve each unique literal model once.

    Args:
        plan: Compiled passive or active workflow, including handler plans.
        provider: Credential-scoped metadata resolver.

    Returns:
        Shared graph, step and summary fields plus native V2 workload details.
    """
    nodes = {}
    edges = set()
    steps = []
    depths = [0]

    def collect(graph, *, prefix=""):
        workload = discover_workload(graph)
        for name, item in graph.inputs.items():
            nodes[prefix + "$inputs." + name] = "input"
            depths.append(len(item.layout.axes))
        for output in graph.outputs:
            nodes[prefix + "$outputs." + output.name] = "output"
        for category, domains in (
            ("source", graph.sources),
            ("operator", graph.operators),
        ):
            for name, domain in domains.items():
                nodes[f"{prefix}${category}s.{name}"] = category
                depths.extend(len(port.layout.axes) for port in domain.outputs.values())
        for group in graph.output_groups:
            anchor = f"$output_groups.{group.name}"
            nodes[anchor] = "output_group"
            for field in group.outputs:
                nodes[f"{anchor}.{field.name}"] = "output"
        for step, declaration in zip(graph.steps, workload.steps, strict=True):
            node_id = prefix + declaration.node_id
            nodes[node_id] = "step"
            metadata = _step_metadata(step, declaration=declaration, node_id=node_id)
            steps.append(metadata)
            depths.extend(
                [metadata.input_dimensionality, metadata.output_dimensionality]
            )
        for connection in discover_connections(graph):
            source = prefix + connection.source
            target = prefix + connection.target
            nodes.setdefault(source, "boundary")
            nodes.setdefault(target, "boundary")
            edges.add(
                (source, target, "control" if connection.kind == "control" else "data")
            )
        return workload.describe()

    report = collect(plan)
    for handler in plan.reactions.handlers:
        name = "$handlers." + "/".join(handler.path)
        nodes[name] = "handler"
        event = handler.origin.selector
        nodes[event] = "event"
        if handler.origin.kind == "step":
            edges.add((event.split(".events.")[0], event, "control"))
        edges.add((event, name, "control"))
        prefix = name + ": "
        report.setdefault("handlers", {})[name] = collect(handler.plan, prefix=prefix)
        for field in handler.bindings:
            edges.add((name, prefix + "$inputs." + field, "data"))
        for step in handler.plan.steps:
            edges.add((name, prefix + "$steps." + "/".join(step.path), "control"))
    for group in plan.reactions.groups:
        target = "$output_groups." + group.name
        nodes[target] = "output_group"
        for field, output in group.fields.items():
            source = "$handlers." + "/".join(group.handler) + ": $outputs." + output
            nodes[target + "." + field] = "output"
            edges.add((source, target + "." + field, "data"))

    summary = WorkflowSummary(
        models=build_models_inventory(steps, model_metadata_provider=provider),
        max_dimensionality=max(depths),
        steps_by_dimensionality=dict(
            Counter(step.input_dimensionality for step in steps)
        ),
    )
    result = V2Workload(
        nodes=[V2GraphNode(id=key, kind=value) for key, value in nodes.items()],
        edges=[
            GraphEdge(source=source, target=target, kind=kind)
            for source, target, kind in sorted(edges)
        ],
        steps=steps,
        summary=summary,
        report=report,
    )
    return result

import copy
import gzip
import json
from functools import lru_cache
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, Response
from packaging.version import Version
from pydantic import BaseModel
from roboflow_workflows.execution_engine.core import (
    ExecutionEngine,
    get_available_versions,
)
from roboflow_workflows.execution_engine.entities.base import OutputDefinition
from roboflow_workflows.execution_engine.introspection.blocks_loader import (
    load_workflow_blocks,
)
from roboflow_workflows.execution_engine.introspection.workload_entities import (
    WorkflowIntrospection,
)
from roboflow_workflows.execution_engine.v1.compiler.syntactic_parser import (
    get_workflow_schema,
    parse_workflow_definition,
)
from roboflow_workflows.http_contract.describe import (
    describe_workflow_interface,
    describe_workflows_blocks,
)
from roboflow_workflows.http_contract.entities import (
    DescribeBlocksRequest,
    DescribeInterfaceResponse,
    ExecutionEngineVersions,
    PredefinedWorkflowDescribeInterfaceRequest,
    PredefinedWorkflowInferenceRequest,
    WorkflowInferenceResponse,
    WorkflowsBlocksDescription,
    WorkflowsBlocksSchemaDescription,
    WorkflowSpecificationDescribeInterfaceRequest,
    WorkflowSpecificationInferenceRequest,
    WorkflowValidationStatus,
)
from roboflow_workflows.prototypes.block import BlockAirGappedInfo
from starlette.concurrency import run_in_threadpool

from inference_server import configuration
from inference_server.builder.model_cache import has_cached_model_variant
from inference_server.legacy.bridge import SyncLegacyBridge
from inference_server.legacy.common import orjson_response, resolve_api_key
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.middlewares.model_load import REQUEST_WORKFLOW_ID
from inference_server.usage.observer import request_observer
from inference_server.usage.request_hook import report_request_usage
from inference_server.workflows import execution, host, workload
from inference_server.workflows.discovery import V2Interface
from inference_server.workflows.errors import with_workflow_errors
from inference_server.workflows.models_provider import GatewayModelsProvider

router = APIRouter(tags=["workflows"])

MISSING_API_KEY_MESSAGE = (
    "Required Roboflow API key is missing. Visit "
    "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
    "to learn how to retrieve one."
)


def _models_provider(request: Request, api_key: Optional[str]) -> GatewayModelsProvider:
    bridge = SyncLegacyBridge(
        request.app.state.legacy_bridge, request.app.state.loop_bridge
    )
    return GatewayModelsProvider(bridge, api_key, request.scope["path"])


def _gzip_if_requested(
    request: Request, result: BaseModel
) -> Union[BaseModel, Response]:
    if "gzip" not in request.headers.get("Accept-Encoding", ""):
        return result
    response = Response(content=result.model_dump_json())
    response.body = gzip.compress(response.body)
    response.headers["Content-Encoding"] = "gzip"
    response.headers["Content-Length"] = str(len(response.body))
    return response


def _interface(
    definition: dict, api_key: Optional[str] = None
) -> DescribeInterfaceResponse:
    if configuration.ENABLE_WORKFLOWS_V2 and definition.get("version") in (
        "2.0",
        "2.0.0",
    ):
        from inference_server.workflows import v2

        return v2.describe_interface(definition, api_key=api_key)
    return describe_workflow_interface(definition=definition)


async def _run_workflow(
    request: Request,
    workflow_request,
    specification: dict,
    background_tasks: BackgroundTasks,
    api_key: Optional[str],
    profiler,
) -> Response:
    if workflow_request.workflow_id:
        REQUEST_WORKFLOW_ID.set(workflow_request.workflow_id)
    sink_background_tasks = (
        None
        if configuration.LAMBDA or configuration.GCP_SERVERLESS
        else background_tasks
    )
    if configuration.ENABLE_WORKFLOWS_V2 and specification.get("version") in (
        "2.0",
        "2.0.0",
    ):
        from inference_server.workflows import v2

        result = await run_in_threadpool(
            v2.execute,
            specification,
            payload=workflow_request,
            provider=_models_provider(request, api_key),
            background_tasks=sink_background_tasks,
        )
        return orjson_response(result)

    init_parameters = execution.build_init_parameters(
        provider=_models_provider(request, api_key),
        api_key=api_key,
        background_tasks=sink_background_tasks,
        disable_sinks=workflow_request.disable_sinks,
        inner_workflow_dispatch_depth=workflow_request.inner_workflow_dispatch_depth,
        execution_observer=request_observer(),
    )
    result = await run_in_threadpool(
        execution.run_workflow_sync,
        specification=specification,
        workflow_request=workflow_request,
        init_parameters=init_parameters,
        profiler=profiler,
        executor=request.app.state.workflows_executor,
        workflow_id=workflow_request.workflow_id,
        is_preview=getattr(workflow_request, "is_preview", False),
        debug=workflow_request.debug,
    )
    return orjson_response(result)


@router.post(
    "/{workspace_name}/workflows/{workflow_id}/describe_interface",
    response_model=Union[V2Interface, DescribeInterfaceResponse],
    summary="Endpoint to describe interface of predefined workflow",
    description="Checks Roboflow API for workflow definition, once acquired - describes workflow inputs and outputs",
)
@with_workflow_errors
async def describe_predefined_workflow_interface(
    request: Request,
    workspace_name: str,
    workflow_id: str,
    workflow_request: PredefinedWorkflowDescribeInterfaceRequest,
) -> DescribeInterfaceResponse:
    api_key = resolve_api_key(request, None, workflow_request.api_key)
    if api_key is None:
        raise LegacyHTTPError(400, MISSING_API_KEY_MESSAGE)
    specification = await run_in_threadpool(
        host.get_workflow_specification,
        api_key=api_key,
        workspace_id=workspace_name,
        workflow_id=workflow_id,
        use_cache=workflow_request.use_cache,
        workflow_version_id=workflow_request.workflow_version_id,
    )
    return await run_in_threadpool(
        _interface, definition=specification, api_key=api_key
    )


@router.post(
    "/workflows/describe_interface",
    response_model=Union[V2Interface, DescribeInterfaceResponse],
    summary="Endpoint to describe interface of workflow given in request",
    description="Parses workflow definition and retrieves describes inputs and outputs",
)
@with_workflow_errors
async def describe_workflow_specification_interface(
    request: Request,
    workflow_request: WorkflowSpecificationDescribeInterfaceRequest,
) -> DescribeInterfaceResponse:
    api_key = resolve_api_key(request, None, workflow_request.api_key)
    if api_key is None:
        raise LegacyHTTPError(400, MISSING_API_KEY_MESSAGE)
    return await run_in_threadpool(
        _interface, definition=workflow_request.specification, api_key=api_key
    )


if not configuration.DISABLE_WORKFLOW_WORKLOAD_ENDPOINTS:

    @router.post(
        "/{workspace_name}/workflows/{workflow_id}/describe_workload",
        response_model=Union[WorkflowIntrospection, workload.V2Workload],
        summary="[EXPERIMENTAL] Endpoint to describe compile-time workload of predefined workflow",
        description="[EXPERIMENTAL] Checks Roboflow API for workflow definition, once acquired - inspects it structurally "
        "and describes the graph, per-step work operations, restrictions, dependent resources and model "
        "inventory. Nothing is executed: no block is initialised, no model is loaded and no custom Python "
        "code is evaluated.",
    )
    @with_workflow_errors
    async def describe_predefined_workflow_workload(
        request: Request,
        workspace_name: str,
        workflow_id: str,
        workflow_request: workload.PredefinedWorkflowDescribeWorkloadRequest,
    ) -> Union[WorkflowIntrospection, workload.V2Workload]:
        api_key = resolve_api_key(request, None, workflow_request.api_key)
        if api_key is None:
            raise LegacyHTTPError(400, MISSING_API_KEY_MESSAGE)
        specification = await run_in_threadpool(
            host.get_workflow_specification,
            api_key=api_key,
            workspace_id=workspace_name,
            workflow_id=workflow_id,
            use_cache=workflow_request.use_cache,
            workflow_version_id=workflow_request.workflow_version_id,
        )
        return await run_in_threadpool(
            workload.describe_workload, definition=specification, api_key=api_key
        )

    @router.post(
        "/workflows/describe_workload",
        response_model=Union[WorkflowIntrospection, workload.V2Workload],
        summary="[EXPERIMENTAL] Endpoint to describe compile-time workload of workflow given in request",
        description="[EXPERIMENTAL] Parses and structurally inspects the workflow definition, describing the graph, "
        "per-step work operations, restrictions, dependent resources and model inventory. Nothing is "
        "executed: no block is initialised, no model is loaded and no custom Python code is evaluated.",
    )
    @with_workflow_errors
    async def describe_workflow_specification_workload(
        request: Request,
        workflow_request: workload.WorkflowSpecificationDescribeWorkloadRequest,
    ) -> Union[WorkflowIntrospection, workload.V2Workload]:
        # Same key contract as `describe_interface`: body or Bearer header, one
        # of the two is required. The key is also the credential the optional
        # model metadata lookup runs under.
        api_key = resolve_api_key(request, None, workflow_request.api_key)
        if api_key is None:
            raise LegacyHTTPError(400, MISSING_API_KEY_MESSAGE)
        return await run_in_threadpool(
            workload.describe_workload,
            definition=workflow_request.specification,
            api_key=api_key,
        )


@router.post(
    "/{workspace_name}/workflows/{workflow_id}",
    response_model=WorkflowInferenceResponse,
    summary="Endpoint to run predefined workflow",
    description="Checks Roboflow API for workflow definition, once acquired - parses and executes injecting runtime parameters from request body",
)
@router.post(
    "/infer/workflows/{workspace_name}/{workflow_id}",
    response_model=WorkflowInferenceResponse,
    summary="[LEGACY] Endpoint to run predefined workflow",
    description="Checks Roboflow API for workflow definition, once acquired - parses and executes injecting runtime parameters from request body. This endpoint is deprecated and will be removed end of Q2 2024",
    deprecated=True,
)
@with_workflow_errors
@report_request_usage
async def infer_from_predefined_workflow(
    request: Request,
    workspace_name: str,
    workflow_id: str,
    workflow_request: PredefinedWorkflowInferenceRequest,
    background_tasks: BackgroundTasks,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
) -> Response:
    api_key = resolve_api_key(request, None, workflow_request.api_key)
    profiler = execution.make_profiler(workflow_request.enable_profiling)
    with profiler.profile_execution_phase(
        name="workflow_definition_fetching",
        categories=["inference_package_operation"],
    ):
        specification = await run_in_threadpool(
            host.get_workflow_specification,
            api_key=api_key,
            workspace_id=workspace_name,
            workflow_id=workflow_id,
            use_cache=workflow_request.use_cache,
            workflow_version_id=workflow_request.workflow_version_id,
        )
    if not workflow_request.workflow_id:
        workflow_request.workflow_id = workflow_id
    return await _run_workflow(
        request=request,
        workflow_request=workflow_request,
        specification=specification,
        background_tasks=background_tasks,
        api_key=api_key,
        profiler=profiler,
    )


@router.post(
    "/workflows/run",
    response_model=WorkflowInferenceResponse,
    summary="Endpoint to run workflow specification provided in payload",
    description="Parses and executes workflow specification, injecting runtime parameters from request body.",
)
@router.post(
    "/infer/workflows",
    response_model=WorkflowInferenceResponse,
    summary="[LEGACY] Endpoint to run workflow specification provided in payload",
    description="Parses and executes workflow specification, injecting runtime parameters from request body. This endpoint is deprecated and will be removed end of Q2 2024.",
    deprecated=True,
)
@with_workflow_errors
@report_request_usage
async def infer_from_workflow(
    request: Request,
    workflow_request: WorkflowSpecificationInferenceRequest,
    background_tasks: BackgroundTasks,
    countinference: Optional[bool] = None,
    service_secret: Optional[str] = None,
) -> Response:
    api_key = resolve_api_key(request, None, workflow_request.api_key)
    return await _run_workflow(
        request=request,
        workflow_request=workflow_request,
        specification=workflow_request.specification,
        background_tasks=background_tasks,
        api_key=api_key,
        profiler=execution.make_profiler(workflow_request.enable_profiling),
    )


@router.get(
    "/workflows/execution_engine/versions",
    response_model=ExecutionEngineVersions,
    summary="Returns available Execution Engine versions sorted from oldest to newest",
    description="Returns available Execution Engine versions sorted from oldest to newest",
)
@with_workflow_errors
async def get_execution_engine_versions() -> ExecutionEngineVersions:
    versions = get_available_versions()
    if configuration.ENABLE_WORKFLOWS_V2:
        versions = [*versions, "2.0"]
    return ExecutionEngineVersions(versions=versions)


def _enrich_with_air_gapped_info(
    result: WorkflowsBlocksDescription,
) -> WorkflowsBlocksDescription:
    enriched_blocks = []
    for block in result.blocks:
        air_gapped_info = _air_gapped_info_for_block(block.manifest_class).to_dict()
        for key in ("required_model_capabilities", "compatible_model_architectures"):
            if key in block.block_schema:
                air_gapped_info[key] = copy.deepcopy(block.block_schema[key])
        enriched_schema = copy.deepcopy(block.block_schema)
        enriched_schema.setdefault("json_schema_extra", {})
        enriched_schema["json_schema_extra"]["air_gapped_info"] = air_gapped_info
        enriched_blocks.append(
            block.model_copy(update={"block_schema": enriched_schema})
        )
    enriched_result = result.model_copy(update={"blocks": enriched_blocks})

    return enriched_result


def _air_gapped_info_for_block(manifest_class: Any) -> BlockAirGappedInfo:
    task_types = manifest_class.get_compatible_task_types()
    availability = manifest_class.get_air_gapped_availability()
    if not availability.available:
        return BlockAirGappedInfo(
            available=False,
            reason=availability.reason,
            compatible_task_types=task_types,
        )

    model_variants = manifest_class.get_supported_model_variants()
    if model_variants is not None:
        cached = has_cached_model_variant(model_variants)
        representative_id = model_variants[0] if model_variants else None
        return BlockAirGappedInfo(
            available=cached,
            reason=None if cached else "missing_cache_artifacts",
            model_id=representative_id,
            compatible_task_types=task_types,
        )

    return BlockAirGappedInfo(available=True, compatible_task_types=task_types)


@router.get(
    "/workflows/blocks/describe",
    response_model=WorkflowsBlocksDescription,
    summary="[LEGACY] Endpoint to get definition of workflows blocks that are accessible",
    description="Endpoint provides detailed information about workflows building blocks that are "
    "accessible in the inference server. This information could be used to programmatically "
    "build / display workflows.",
    deprecated=True,
)
@with_workflow_errors
async def describe_blocks(
    request: Request,
    air_gapped: bool = Query(False),
) -> Union[WorkflowsBlocksDescription, Response]:
    result = await run_in_threadpool(
        describe_workflows_blocks,
        workspace_resolver=host.WORKSPACE_RESOLVER,
    )
    if air_gapped and configuration.ENABLE_BUILDER:
        result = await run_in_threadpool(_enrich_with_air_gapped_info, result)
    return _gzip_if_requested(request, result)


@router.post(
    "/workflows/blocks/describe",
    response_model=Union[WorkflowsBlocksDescription, dict],
    summary="[EXPERIMENTAL] Endpoint to get definition of workflows blocks that are accessible",
    description="Endpoint provides detailed information about workflows building blocks that are "
    "accessible in the inference server. This information could be used to programmatically "
    "build / display workflows. Additionally - in request body one can specify list of "
    "dynamic blocks definitions which will be transformed into blocks and used to generate "
    "schemas and definitions of connections. Select execution_engine_version 2.0 "
    "for the installed V2 catalogue and resource diagnostics.",
)
@with_workflow_errors
async def describe_blocks_with_dynamic_definitions(
    request: Request,
    request_payload: Optional[DescribeBlocksRequest] = None,
    air_gapped: bool = Query(False),
) -> Union[WorkflowsBlocksDescription, Response]:
    dynamic_blocks_definitions = None
    requested_execution_engine_version = None
    body_api_key = None
    if request_payload is not None:
        dynamic_blocks_definitions = request_payload.dynamic_blocks_definitions
        requested_execution_engine_version = request_payload.execution_engine_version
        body_api_key = request_payload.api_key
    api_key = resolve_api_key(
        request, request.query_params.get("api_key"), body_api_key
    )
    if requested_execution_engine_version in ("2.0", "2.0.0"):
        if dynamic_blocks_definitions:
            raise HTTPException(422, "V2 dynamic definitions are disabled.")
        return await _v2_document(request, catalogue=True)
    result = await run_in_threadpool(
        describe_workflows_blocks,
        dynamic_blocks_definitions=dynamic_blocks_definitions,
        requested_execution_engine_version=requested_execution_engine_version,
        api_key=api_key,
        workspace_resolver=host.WORKSPACE_RESOLVER,
    )
    if air_gapped and configuration.ENABLE_BUILDER:
        result = await run_in_threadpool(_enrich_with_air_gapped_info, result)
    return _gzip_if_requested(request, result)


@lru_cache(maxsize=4)
def _v2_payloads(*, video: bool, catalogue: bool) -> tuple[bytes, bytes]:
    from inference_server.workflows import v2
    from inference_server.workflows.schema import definition_schema

    document = v2.catalogue_description(video=video)
    if not catalogue:
        document = {"schema": definition_schema(document)}
    raw = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    return raw, gzip.compress(raw, compresslevel=4)


async def _v2_document(request: Request, *, catalogue: bool) -> Response:
    if not configuration.ENABLE_WORKFLOWS_V2:
        raise HTTPException(422, "Workflows V2 is disabled.")
    raw, compressed = await run_in_threadpool(
        _v2_payloads,
        video=configuration.ENABLE_STREAM_API
        and configuration.ENABLE_WORKFLOWS_V2_VIDEO,
        catalogue=catalogue,
    )
    headers = {"Vary": "Accept-Encoding"}
    if "gzip" in request.headers.get("Accept-Encoding", ""):
        headers["Content-Encoding"] = "gzip"
        raw = compressed
    return Response(content=raw, media_type="application/json", headers=headers)


def _check_discovery_version(version: Optional[str]) -> None:
    if version is None or not configuration.ENABLE_WORKFLOWS_V2:
        return
    try:
        requested = Version(version)
    except ValueError:
        raise HTTPException(422, "Unknown workflow execution engine version.") from None
    if requested.major != 1 or not any(
        Version(candidate) >= requested for candidate in get_available_versions()
    ):
        raise HTTPException(422, "Unknown workflow execution engine version.")


@router.get(
    "/workflows/definition/schema",
    response_model=WorkflowsBlocksSchemaDescription,
    summary="Fetch the workflow definition schema for an execution engine",
    description="Defaults to the V1 JSON Schema. Select 2.0 for V2 JSON Schema.",
)
@with_workflow_errors
async def get_workflow_definition_schema(
    request: Request,
    execution_engine_version: Optional[str] = Query(
        None, description="Execution engine version, for example 2.0."
    ),
) -> Union[WorkflowsBlocksSchemaDescription, Response]:
    if configuration.ENABLE_WORKFLOWS_V2 and execution_engine_version in (
        "2.0",
        "2.0.0",
    ):
        return await _v2_document(request, catalogue=False)

    _check_discovery_version(execution_engine_version)
    schema = await run_in_threadpool(get_workflow_schema)
    return _gzip_if_requested(request, WorkflowsBlocksSchemaDescription(schema=schema))


@router.post(
    "/workflows/blocks/dynamic_outputs",
    response_model=Union[List[OutputDefinition], dict],
    summary="[EXPERIMENTAL] Endpoint to get definition of dynamic output for workflow step",
    description="Endpoint to be used when step outputs can be discovered only after "
    "filling manifest with data.",
)
@with_workflow_errors
async def get_dynamic_block_outputs(
    step_manifest: Dict[str, Any],
    execution_engine_version: Optional[str] = Query(
        None, description="Select 2.0 for V2 output ports."
    ),
) -> Union[List[OutputDefinition], dict]:
    if configuration.ENABLE_WORKFLOWS_V2 and execution_engine_version in (
        "2.0",
        "2.0.0",
    ):
        from inference_server.workflows import v2

        return await run_in_threadpool(v2.dynamic_outputs, step_manifest)
    _check_discovery_version(execution_engine_version)

    return await run_in_threadpool(_dynamic_block_outputs, step_manifest)


def _dynamic_block_outputs(step_manifest: Dict[str, Any]) -> List[OutputDefinition]:
    dummy_workflow_definition = {
        "version": "1.0",
        "inputs": [],
        "steps": [step_manifest],
        "outputs": [],
    }
    parsed_definition = parse_workflow_definition(
        raw_workflow_definition=dummy_workflow_definition,
        available_blocks=load_workflow_blocks(),
    )
    return parsed_definition.steps[0].get_actual_outputs()


@router.post(
    "/workflows/validate",
    response_model=WorkflowValidationStatus,
    summary="[EXPERIMENTAL] Endpoint to validate",
    description="Endpoint provides a way to check validity of JSON workflow definition.",
)
@with_workflow_errors
async def validate_workflow(
    request: Request,
    specification: dict,
    api_key: Optional[str] = Query(
        None,
        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
    ),
) -> WorkflowValidationStatus:
    if configuration.ENABLE_WORKFLOWS_V2 and specification.get("version") in (
        "2.0",
        "2.0.0",
    ):
        from inference_server.workflows import v2

        await run_in_threadpool(
            v2.inspect_plan,
            specification,
            api_key=resolve_api_key(request, api_key, None),
        )
        return WorkflowValidationStatus(status="ok")

    resolved_key = resolve_api_key(request, api_key, None)
    init_parameters = execution.build_init_parameters(
        provider=_models_provider(request, resolved_key),
        api_key=resolved_key,
        background_tasks=None,
        disable_sinks=False,
        inner_workflow_dispatch_depth=0,
        step_execution_mode=host.SERVER_WORKFLOWS_CONFIGURATION.engine.step_execution_mode,
    )
    execution_engine = await run_in_threadpool(
        ExecutionEngine.init,
        workflow_definition=specification,
        init_parameters=init_parameters,
        max_concurrent_steps=configuration.WORKFLOWS_MAX_CONCURRENT_STEPS,
        prevent_local_images_loading=True,
        step_error_handler=host.step_error_handler,
    )
    # Validation never runs the workflow, so no sink task can still need a
    # block: release what the initialised blocks hold right away.
    await run_in_threadpool(execution_engine.close)
    return WorkflowValidationStatus(status="ok")

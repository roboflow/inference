import json
import os
import shutil
import tarfile
import tempfile
import unicodedata
from datetime import datetime, timedelta, timezone
from functools import partial
from io import BytesIO
from multiprocessing.pool import Pool, ThreadPool
from threading import Lock
from typing import Dict, Generator, List, Optional, Set, TextIO, Tuple, Union
from uuid import uuid4

import backoff
import requests
import supervision as sv
from pydantic import BaseModel, ValidationError
from requests import Timeout
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, TaskID
from rich.table import Table
from rich.text import Text
from tqdm import tqdm

from inference_cli.lib.env import API_BASE_URL
from inference_cli.lib.roboflow_cloud.common import (
    get_workspace,
    handle_response_errors,
    read_jsonl_file,
)
from inference_cli.lib.roboflow_cloud.config import (
    MAX_DOWNLOAD_THREADS,
    MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST,
    MAX_SHARD_SIZE,
    MAX_SHARDS_UPLOAD_PROCESSES,
    MIN_IMAGES_TO_FORM_SHARD,
    REQUEST_TIMEOUT,
    SUGGESTED_MAX_VIDEOS_IN_BATCH,
)
from inference_cli.lib.roboflow_cloud.data_staging.entities import (
    BatchMetadata,
    DownloadLogEntry,
    FileMetadata,
    ImageReferencesIngestResponse,
    ListBatchesResponse,
    ListBatchResponse,
    ListMultipartBatchPartsResponse,
    MultipartBatchPartMetadata,
    PageOfBatchShardsStatuses,
    ShardDetails,
    VideoReferencesIngestResponse,
)
from inference_cli.lib.roboflow_cloud.errors import (
    RetryError,
    RFAPICallError,
    RoboflowCloudCommandError,
)
from inference_cli.lib.utils import (
    IMAGES_EXTENSIONS,
    VIDEOS_EXTENSIONS,
    create_batches,
    get_all_images_in_directory,
    get_all_videos_in_directory,
)

# Longest file name, in bytes, that common file systems accept.
MAX_FILE_NAME_BYTES = 255

# File name, part name and shard id of a batch file. Kept as separate fields:
# joined into one text, different files can read the same.
FileMetadataKey = Tuple[str, str, Optional[str]]


def display_batches(api_key: str, pages: int, page_size: Optional[int]) -> None:
    workspace = get_workspace(api_key=api_key)
    batches = list_batches(
        workspace=workspace, api_key=api_key, pages=pages, page_size=page_size
    )
    if len(batches) == 0:
        print("No batches found")
        return None
    console = Console()
    pages_status = f"(pages {pages} of ...)"
    table = Table(
        title=f"Roboflow Data Staging Batches {pages_status}", show_lines=True
    )
    table.add_column("ID", justify="center", style="cyan", no_wrap=True)
    table.add_column("Name", justify="center", width=32, overflow="ellipsis")
    table.add_column("Content", justify="center", style="blue")
    table.add_column("Expiry", justify="center")
    table.add_column("Batch Type", justify="center")
    for batch in batches:
        expiry_date_string = batch.expiry_date.strftime("%d/%m/%Y")
        if (batch.expiry_date - datetime.now(timezone.utc)) <= timedelta(days=3):
            expiry_date_string = f"[bold red]{expiry_date_string}[/bold red]"
        else:
            expiry_date_string = f"[dark_cyan]{expiry_date_string}[/dark_cyan]"
        table.add_row(
            batch.batch_id,
            batch.display_name,
            batch.batch_content_type,
            expiry_date_string,
            batch.batch_type,
        )
    console.print(table)


def list_batches(
    workspace: str,
    api_key: str,
    pages: Optional[int],
    page_size: Optional[int],
) -> List[BatchMetadata]:
    return list(
        iterate_batches(
            workspace=workspace,
            api_key=api_key,
            pages=pages,
            page_size=page_size,
        )
    )


def iterate_batches(
    workspace: str,
    api_key: str,
    pages: Optional[int],
    page_size: Optional[int],
) -> Generator[BatchMetadata, None, None]:
    next_page_token = None
    pages_fetched = 0
    while True:
        if pages is not None and pages_fetched >= pages:
            break
        listing_page = get_workspace_batches_list_page(
            workspace=workspace,
            api_key=api_key,
            page_size=page_size,
            next_page_token=next_page_token,
        )
        yield from listing_page.batches
        next_page_token = listing_page.next_page_token
        if next_page_token is None:
            break
        pages_fetched += 1


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def get_workspace_batches_list_page(
    workspace: str,
    api_key: str,
    page_size: Optional[int],
    next_page_token: Optional[str] = None,
) -> ListBatchesResponse:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    if page_size is not None:
        params["pageSize"] = page_size
    if next_page_token is not None:
        params["nextPageToken"] = next_page_token
    try:
        response = requests.get(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as e:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from e
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `get_workspace_batches_list_page(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is backend-heavy, but problem may be caused by several "
            f"reasons - including network connectivity issues on your end (or, of course, slow responses on Roboflow "
            f"API side). Verify connectivity and try again. You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="list batches")
    try:
        return ListBatchesResponse.model_validate(response.json())
    except ValueError as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error


def get_batch_content(
    batch_id: str,
    api_key: str,
    part_names: Optional[Set[str]] = None,
    limit: Optional[int] = None,
    output_file: Optional[str] = None,
) -> None:
    workspace = get_workspace(api_key=api_key)
    metadata = get_batch_metadata(
        workspace=workspace, batch_id=batch_id, api_key=api_key
    )
    if metadata.batch_type == "multipart-batch":
        return get_content_of_multipart_batch(
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            part_names=part_names,
            limit=limit,
            output_file=output_file,
        )
    if part_names is not None:
        raise ValueError(
            f"Requested listing of parts {part_names}, but batch is not multipart-batch."
        )
    return get_content_of_simple_or_sharded_batch(
        workspace=workspace,
        batch_id=batch_id,
        api_key=api_key,
        limit=limit,
        output_file=output_file,
    )


def get_content_of_simple_or_sharded_batch(
    workspace: str,
    batch_id: str,
    api_key: str,
    limit: Optional[int] = None,
    output_file: Optional[str] = None,
) -> None:
    if output_file:
        saver = MetadataSaver.init(file_path=output_file)
        on_new_metadata = saver.save_metadata
    else:
        on_new_metadata = lambda m: print(m.model_dump())
    for metadata in iterate_batch_content(
        workspace=workspace,
        batch_id=batch_id,
        api_key=api_key,
        limit=limit,
    ):
        on_new_metadata(metadata)


def get_content_of_multipart_batch(
    workspace: str,
    batch_id: str,
    api_key: str,
    part_names: Optional[Set[str]] = None,
    limit: Optional[int] = None,
    output_file: Optional[str] = None,
) -> None:
    parts = list_multipart_batch_parts(
        workspace=workspace, batch_id=batch_id, api_key=api_key
    )
    filtered_parts = (
        parts if part_names is None else [p for p in parts if p.part_name in part_names]
    )
    if output_file:
        saver = MetadataSaver.init(file_path=output_file)
        on_new_metadata = saver.save_metadata
    else:
        on_new_metadata = lambda m: print(m.model_dump())
    for part in filtered_parts:
        part_elements_listed = 0
        for metadata in iterate_batch_content(
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            part_name=part.part_name,
            limit=limit,
        ):
            on_new_metadata(metadata)
            part_elements_listed += 1
        if limit is not None:
            limit = max(0, limit - part_elements_listed)


class MetadataSaver:

    @classmethod
    def init(cls, file_path: str) -> "MetadataSaver":
        abs_path = os.path.abspath(file_path)
        parent_dir = os.path.dirname(abs_path)
        os.makedirs(parent_dir, exist_ok=True)
        file_handler = open(abs_path, "w")
        return cls(file_handler=file_handler)

    def __init__(self, file_handler: TextIO):
        self._file_handler = file_handler

    def save_metadata(self, metadata: Union[dict, BaseModel]) -> None:
        if isinstance(metadata, dict):
            serialized_metadata = json.dumps(metadata)
        else:
            serialized_metadata = metadata.model_dump_json()
        self._file_handler.write(f"{serialized_metadata}\n")

    def __del__(self):
        self._file_handler.close()


def list_batch_content(
    workspace: str,
    batch_id: str,
    api_key: str,
    part_name: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[FileMetadata]:
    return list(
        iterate_batch_content(
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            part_name=part_name,
            limit=limit,
        )
    )


def iterate_batch_content(
    workspace: str,
    batch_id: str,
    api_key: str,
    part_name: Optional[str] = None,
    limit: Optional[int] = None,
) -> Generator[FileMetadata, None, None]:
    if limit is not None and limit <= 0:
        return None
    items_listed = 0
    next_page_token = None
    while limit is None or items_listed < limit:
        listing_page = get_one_page_of_batch_content(
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            next_page_token=next_page_token,
            part_name=part_name,
        )
        for element in listing_page.files_metadata:
            if limit is not None and items_listed >= limit:
                break
            items_listed += 1
            yield element
        next_page_token = listing_page.next_page_token
        if next_page_token is None:
            break


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def get_one_page_of_batch_content(
    workspace: str,
    batch_id: str,
    api_key: str,
    page_size: Optional[int] = None,
    next_page_token: Optional[str] = None,
    part_name: Optional[str] = None,
) -> ListBatchResponse:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    if page_size is not None:
        params["pageSize"] = page_size
    if next_page_token is not None:
        params["nextPageToken"] = next_page_token
    if part_name is not None:
        params["partName"] = part_name
    try:
        response = requests.get(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/list",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as e:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from e
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `get_workspace_batches_list_page(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is backend-heavy, but problem may be caused by several "
            f"reasons - including network connectivity issues on your end (or, of course, slow responses on Roboflow "
            f"API side). Verify connectivity and try again. You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="list batche")
    try:
        return ListBatchResponse.model_validate(response.json())
    except ValueError as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error


class DataImportLog:

    @classmethod
    def init(cls, sources_dir: str, batch_id: str) -> "DataImportLog":
        file_path = os.path.join(sources_dir, f".import_log-{batch_id}")
        if not os.path.exists(file_path):
            file_descriptor = open(file_path, "w+")
        else:
            file_descriptor = open(file_path, "r+")
        log_content = {
            line.strip()
            for line in file_descriptor.readlines()
            if len(line.strip()) > 0
        }
        return cls(log_file=file_descriptor, log_content=log_content)

    def __init__(self, log_file: TextIO, log_content: Set[str]):
        self._log_file = log_file
        self._log_content = log_content
        self._lock = Lock()

    def is_file_recorded(self, path: str) -> bool:
        return path in self._log_content

    def record_files(self, paths: List[str]) -> None:
        with self._lock:
            for path in paths:
                self._log_file.write(f"{path}\n")
                self._log_content.add(path)

    def record_file(self, path: str) -> None:
        with self._lock:
            self._log_file.write(f"{path}\n")
            self._log_content.add(path)


def create_images_batch_from_directory(
    directory: str,
    batch_id: str,
    api_key: str,
    batch_name: Optional[str] = None,
    ingest_id: Optional[str] = None,
    notifications_url: Optional[str] = None,
) -> None:
    workspace = get_workspace(api_key=api_key)
    images_paths = get_all_images_in_directory(input_directory=directory)
    upload_log = DataImportLog.init(sources_dir=directory, batch_id=batch_id)
    deduplicated_images = [
        path for path in images_paths if not upload_log.is_file_recorded(path=path)
    ]
    if len(images_paths) > MIN_IMAGES_TO_FORM_SHARD:
        upload_images_to_sharded_batch(
            images_paths=deduplicated_images,
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            batch_name=batch_name,
            upload_log=upload_log,
            ingest_id=ingest_id,
            notifications_url=notifications_url,
        )
        return None
    if notifications_url:
        print(f"Ingesting images to simple-batch - notification URL will be ignored.")
    upload_images_to_simple_batch(
        images_paths=deduplicated_images,
        workspace=workspace,
        batch_id=batch_id,
        api_key=api_key,
        batch_name=batch_name,
        upload_log=upload_log,
    )


def create_images_batch_from_references_file(
    references: str,
    batch_id: str,
    api_key: str,
    ingest_id: Optional[str] = None,
    batch_name: Optional[str] = None,
    notifications_url: Optional[str] = None,
    notification_categories: Optional[List[str]] = None,
) -> None:
    workspace = get_workspace(api_key=api_key)
    if references.startswith("http://"):
        raise ValueError("Only HTTPS links are allowed to point references.")
    if not references.startswith("https://"):
        return create_images_batch_from_local_references_file(
            workspace=workspace,
            references=references,
            batch_id=batch_id,
            api_key=api_key,
            ingest_id=ingest_id,
            batch_name=batch_name,
            notifications_url=notifications_url,
            notification_categories=notification_categories,
        )
    response = trigger_images_references_ingest(
        workspace=workspace,
        batch_id=batch_id,
        references=references,
        api_key=api_key,
        ingest_id=ingest_id,
        batch_name=batch_name,
        notifications_url=notifications_url,
        notification_categories=notification_categories,
    )
    print(f"Your ingest ID: {response.ingest_id}")
    if notifications_url:
        print(f"Monitor updates that will be sent to: {notifications_url}")
        print(
            f"You can also use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` command "
            f"to check progress."
        )
    else:
        print(
            f"Use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` "
            "command to watch the ingest progress. If you want automated updates - use `--notifications-url` option "
            "of this command."
        )


def create_images_batch_from_local_references_file(
    workspace: str,
    references: str,
    batch_id: str,
    api_key: str,
    ingest_id: Optional[str] = None,
    batch_name: Optional[str] = None,
    notifications_url: Optional[str] = None,
    notification_categories: Optional[List[str]] = None,
) -> None:
    try:
        references = read_jsonl_file(path=references)
        if not references:
            raise ValueError("Empty reference file")
    except (OSError, ValueError) as error:
        raise ValueError(
            "Could not decode references file - provide JSONL document that contain "
            "list of JSON documents with keys 'name' and 'url` to describe all files "
            'you want to ingest. Document format: {"name": "<your-file-name>", "url": '
            '"https://<signed-url-from-cloud>"}'
        ) from error
    ingest_parts = list(
        create_batches(
            sequence=references, batch_size=MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST
        )
    )
    if len(ingest_parts) > 1:
        print(
            f"Your ingest exceeds {MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST} files - we split the ingest "
            f"into {len(ingest_parts)} chunks."
        )
    for part_id, part in enumerate(ingest_parts):
        if ingest_id is not None and len(ingest_parts) > 1:
            ingest_id = f"{ingest_id}-{part_id}"
        response = trigger_images_references_ingest(
            workspace=workspace,
            batch_id=batch_id,
            references=part,
            api_key=api_key,
            ingest_id=ingest_id,
            batch_name=batch_name,
            notifications_url=notifications_url,
            notification_categories=notification_categories,
        )
        print(f"Your ingest ID: {response.ingest_id}")
        print(
            f"System will create the following shards in batch {batch_id}: {response.shard_ids}"
        )
        if response.duplicated:
            print(
                "Your request was deduplicated - either it was retried by CLI on initial "
                "request failure or you attempt to use the same references file you used in the past."
            )
    if notifications_url:
        print(f"Monitor updates that will be sent to: {notifications_url}")
        print(
            f"You can also use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` command "
            f"to check progress."
        )
    else:
        print(
            f"Use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` "
            "command to watch the ingest progress. If you want automated updates - use `--notifications-url` option "
            "of this command."
        )


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def trigger_images_references_ingest(
    workspace: str,
    batch_id: str,
    references: Union[str, List[dict]],
    api_key: str,
    ingest_id: Optional[str] = None,
    batch_name: Optional[str] = None,
    notifications_url: Optional[str] = None,
    notification_categories: Optional[List[str]] = None,
) -> ImageReferencesIngestResponse:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    if batch_name is not None:
        params["displayName"] = batch_name
    elif batch_id is not None:
        params["displayName"] = batch_id
    payload = {}
    if isinstance(references, list):
        payload["imageReferences"] = references
    else:
        payload["imageReferencesURL"] = references
    if ingest_id:
        payload["ingestId"] = ingest_id
    if notifications_url:
        payload["notificationsURL"] = notifications_url
    if notification_categories:
        payload["notificationCategories"] = notification_categories
    try:
        response = requests.post(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/bulk-upload/image-references",
            params=params,
            timeout=2 * REQUEST_TIMEOUT,
            json=payload,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as error:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from error
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `trigger_images_references_ingest(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation may be both transfer-heavy and "
            f"backend-heavy (especially when ingesting local file with large number of references), "
            f"and problem may be caused by several reasons - including network connectivity issues on your end "
            f"(or, of course, slow responses on Roboflow API side). Verify connectivity and try again. "
            f"You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="trigger images ingest")
    try:
        response_data = response.json()
        return ImageReferencesIngestResponse.model_validate(response_data)
    except (ValidationError, ValueError, KeyError) as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error


def create_images_batch_from_roboql_query(
    query: str,
    batch_id: str,
    api_key: str,
    ingest_id: Optional[str] = None,
    batch_name: Optional[str] = None,
    notifications_url: Optional[str] = None,
) -> None:
    workspace = get_workspace(api_key=api_key)
    trigger_roboql_batch_ingest(
        workspace=workspace,
        batch_id=batch_id,
        query=query,
        api_key=api_key,
        ingest_id=ingest_id,
        batch_name=batch_name,
        notifications_url=notifications_url,
    )
    print(
        f"RoboQL ingest accepted for batch '{batch_id}'. The batch is materialised "
        "asynchronously by the data-staging worker — initial counts will be zero "
        "until the worker registers shards."
    )
    if notifications_url:
        print(f"Monitor updates that will be sent to: {notifications_url}")
    print(
        f"Use `inference rf-cloud data-staging show-batch-details --batch-id {batch_id}` "
        "to inspect the batch once it appears, and "
        f"`inference rf-cloud data-staging list-batch-content --batch-id {batch_id}` "
        "to list its files once the worker has staged them."
    )


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def trigger_roboql_batch_ingest(
    workspace: str,
    batch_id: str,
    query: str,
    api_key: str,
    ingest_id: Optional[str] = None,
    batch_name: Optional[str] = None,
    notifications_url: Optional[str] = None,
) -> None:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    payload: Dict[str, Union[str, None]] = {"query": query}
    if batch_name is not None:
        payload["displayName"] = batch_name
    if ingest_id is not None:
        payload["ingestId"] = ingest_id
    if notifications_url is not None:
        payload["notificationsURL"] = notifications_url
    try:
        response = requests.post(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/roboql-ingest",
            params=params,
            timeout=REQUEST_TIMEOUT,
            json=payload,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as error:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from error
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `trigger_roboql_batch_ingest(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. Verify connectivity and try again. "
            f"You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env variable to a larger "
            f"value (in seconds), e.g. `export ROBOFLOW_API_REQUEST_TIMEOUT=120`. "
            f"If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="trigger RoboQL ingest")


def create_videos_batch_from_directory(
    directory: str,
    batch_id: str,
    api_key: str,
    batch_name: Optional[str],
) -> None:
    workspace = get_workspace(api_key=api_key)
    video_paths = get_all_videos_in_directory(input_directory=directory)
    video_paths = _filter_out_malformed_videos(video_paths=video_paths)
    upload_log = DataImportLog.init(sources_dir=directory, batch_id=batch_id)
    if len(video_paths) > SUGGESTED_MAX_VIDEOS_IN_BATCH:
        print(
            f"You try to upload {len(video_paths)} to single batch. "
            f"Suggested max size is: {SUGGESTED_MAX_VIDEOS_IN_BATCH}."
        )
    video_paths = [
        path for path in video_paths if not upload_log.is_file_recorded(path=path)
    ]
    for video in tqdm(video_paths, desc="Uploading video files..."):
        upload_video(
            video_path=video,
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            upload_log=upload_log,
            batch_name=batch_name,
        )


def create_videos_batch_from_references_file(
    references: str,
    batch_id: str,
    api_key: str,
    ingest_id: Optional[str] = None,
    batch_name: Optional[str] = None,
    notifications_url: Optional[str] = None,
    notification_categories: Optional[List[str]] = None,
) -> None:
    workspace = get_workspace(api_key=api_key)
    if references.startswith("http://"):
        raise ValueError("Only HTTPS links are allowed to point references.")
    if not references.startswith("https://"):
        try:
            references = read_jsonl_file(path=references)
            if not references:
                raise ValueError("Empty reference file")
        except (OSError, ValueError) as error:
            raise ValueError(
                "Could not decode references file - provide JSONL document that contain "
                "list of JSON documents with keys 'name' and 'url` to describe all files "
                'you want to ingest. Document format: {"name": "<your-file-name>", "url": '
                '"https://<signed-url-from-cloud>"}'
            ) from error
    response = trigger_videos_references_ingest(
        workspace=workspace,
        batch_id=batch_id,
        references=references,
        api_key=api_key,
        ingest_id=ingest_id,
        batch_name=batch_name,
        notifications_url=notifications_url,
        notification_categories=notification_categories,
    )
    print(f"Your ingest ID: {response.ingest_id}")
    if response.duplicated:
        print(
            "Your request was deduplicated - either it was retried by CLI on initial "
            "request failure or you attempt to use the same references file you used in the past."
        )
    if notifications_url:
        print(f"Monitor updates that will be sent to: {notifications_url}")
        print(
            f"You can also use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` command "
            f"to check progress."
        )
    else:
        print(
            f"Use `inference rf-cloud data-staging show-batch-details --batch-id {batch_id}` "
            "command to observe ingest progress. If you want automated updates - use `--notifications-url` option "
            "of this command."
        )


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def trigger_videos_references_ingest(
    workspace: str,
    batch_id: str,
    references: Union[str, List[dict]],
    api_key: str,
    ingest_id: Optional[str] = None,
    batch_name: Optional[str] = None,
    notifications_url: Optional[str] = None,
    notification_categories: Optional[List[str]] = None,
) -> VideoReferencesIngestResponse:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    if batch_name is not None:
        params["displayName"] = batch_name
    elif batch_id is not None:
        params["displayName"] = batch_id
    payload = {}
    if isinstance(references, list):
        payload["videoReferences"] = references
    else:
        payload["videoReferencesURL"] = references
    if ingest_id:
        payload["ingestId"] = ingest_id
    if notifications_url:
        payload["notificationsURL"] = notifications_url
    if notification_categories:
        payload["notificationCategories"] = notification_categories
    try:
        response = requests.post(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/bulk-upload/video-references",
            params=params,
            timeout=2 * REQUEST_TIMEOUT,
            json=payload,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as error:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from error
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `trigger_videos_references_ingest(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation may be both transfer-heavy and "
            f"backend-heavy (especially when ingesting local file with large number of references), "
            f"and problem may be caused by several reasons - including network connectivity issues on your end "
            f"(or, of course, slow responses on Roboflow API side). Verify connectivity and try again. "
            "You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="trigger videos ingest")
    try:
        return VideoReferencesIngestResponse.model_validate(response.json())
    except (ValidationError, ValueError, KeyError) as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error


def _filter_out_malformed_videos(video_paths: List[str]) -> List[str]:
    result = []
    for path in tqdm(video_paths, desc="Verifying videos..."):
        try:
            _ = sv.VideoInfo.from_video_path(path)
            result.append(path)
        except Exception:
            print(f"File: {path} is corrupted or is not a video file")
    return result


def upload_images_to_simple_batch(
    images_paths: List[str],
    workspace: str,
    batch_id: str,
    api_key: str,
    batch_name: Optional[str],
    upload_log: DataImportLog,
) -> None:
    upload_image_closure = partial(
        upload_image,
        workspace=workspace,
        batch_id=batch_id,
        api_key=api_key,
        upload_log=upload_log,
        batch_name=batch_name,
    )
    with ThreadPool() as pool:
        for _ in tqdm(
            pool.imap(upload_image_closure, images_paths),
            desc="Uploading images...",
            total=len(images_paths),
        ):
            pass


def upload_images_to_sharded_batch(
    images_paths: List[str],
    workspace: str,
    batch_id: str,
    api_key: str,
    batch_name: Optional[str],
    upload_log: DataImportLog,
    ingest_id: Optional[str] = None,
    notifications_url: Optional[str] = None,
) -> None:
    shards = list(create_batches(sequence=images_paths, batch_size=MAX_SHARD_SIZE))
    if ingest_id is None:
        ingest_id = str(uuid4())
    upload_images_shard_closure = partial(
        pack_and_upload_images_shard,
        workspace=workspace,
        batch_id=batch_id,
        api_key=api_key,
        batch_name=batch_name,
        ingest_id=ingest_id,
        notifications_url=notifications_url,
    )
    with Pool(processes=MAX_SHARDS_UPLOAD_PROCESSES) as pool:
        for paths in tqdm(
            pool.imap(upload_images_shard_closure, shards),
            desc=f"Uploading images shards (each {MAX_SHARD_SIZE} images)...",
            total=len(shards),
        ):
            upload_log.record_files(paths=paths)


def pack_and_upload_images_shard(
    images_paths: List[str],
    workspace: str,
    batch_id: str,
    api_key: str,
    batch_name: Optional[str],
    ingest_id: str,
    notifications_url: Optional[str],
) -> List[str]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        archive_path = os.path.join(tmp_dir, f"{uuid4()}.tar")
        create_images_shard_archive(
            archive_path=archive_path,
            images_paths=images_paths,
            ingest_id=ingest_id,
            notifications_url=notifications_url,
        )
        upload_images_shard(
            archive_path=archive_path,
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            batch_name=batch_name,
        )
        return images_paths


def create_images_shard_archive(
    images_paths: List[str],
    archive_path: str,
    ingest_id: str,
    notifications_url: Optional[str],
) -> None:
    with tarfile.open(archive_path, "w") as tar:
        for image_path in images_paths:
            tar.add(image_path, arcname=os.path.basename(image_path))
        if notifications_url:
            notification_config = {
                "ingestId": ingest_id,
                "notificationsURL": notifications_url,
            }
            json_data = json.dumps(notification_config).encode("utf-8")
            json_file = BytesIO(json_data)
            info = tarfile.TarInfo(name="notification_config.json")
            info.size = len(json_data)
            tar.addfile(info, json_file)


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def upload_image(
    image_path: str,
    workspace: str,
    batch_id: str,
    api_key: str,
    upload_log: DataImportLog,
    batch_name: Optional[str] = None,
) -> None:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    if batch_name is not None:
        params["displayName"] = batch_name
    elif batch_id is not None:
        params["displayName"] = batch_id
    image_file_name = os.path.basename(image_path)
    params["fileName"] = image_file_name
    try:
        with open(image_path, "rb") as f:
            image_content = f.read()
    except OSError as error:
        raise RoboflowCloudCommandError(
            f"Could not read file from {image_path}"
        ) from error
    try:
        response = requests.post(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/upload/image",
            params=params,
            timeout=REQUEST_TIMEOUT,
            files={
                image_file_name: image_content,
            },
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as error:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from error
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `upload_image(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is transfer-heavy but problem may be caused "
            f"by several reasons - including network connectivity issues on your end "
            f"(or, of course, slow responses on Roboflow API side). Verify connectivity and try again. "
            f"You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="upload image")
    upload_log.record_file(path=image_path)


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def upload_video(
    video_path: str,
    workspace: str,
    batch_id: str,
    api_key: str,
    upload_log: DataImportLog,
    batch_name: Optional[str] = None,
) -> None:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    image_file_name = os.path.basename(video_path)
    params["fileName"] = image_file_name
    if batch_name is not None:
        params["displayName"] = batch_name
    elif batch_id is not None:
        params["displayName"] = batch_id
    try:
        response = requests.post(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/upload/video",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as error:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from error
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `upload_video(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is transfer-heavy but problem may be caused "
            f"by several reasons - including network connectivity issues on your end "
            f"(or, of course, slow responses on Roboflow API side). Verify connectivity and try again. "
            f"You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="upload video")
    try:
        response_data = response.json()
        upload_url, extension_headers = (
            response_data["signedURLDetails"]["uploadURL"],
            response_data["signedURLDetails"]["extensionHeaders"],
        )
    except (ValueError, KeyError) as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error
    upload_file_to_cloud(
        file_path=video_path,
        url=upload_url,
        headers=extension_headers,
    )
    upload_log.record_file(path=video_path)


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def upload_images_shard(
    archive_path: str,
    workspace: str,
    batch_id: str,
    api_key: str,
    batch_name: Optional[str],
) -> None:
    # This flow is over-simplified - we should request shard at first and only then pack into archive
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    if batch_name is not None:
        params["displayName"] = batch_name
    elif batch_id is not None:
        params["displayName"] = batch_id
    try:
        response = requests.post(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/bulk-upload/image-files",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as error:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from error
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `upload_images_shard(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is transfer-heavy but problem may be caused "
            f"by several reasons - including network connectivity issues on your end "
            f"(or, of course, slow responses on Roboflow API side). Verify connectivity and try again. "
            "You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="register images shard")
    try:
        response_data = response.json()
        upload_url, extension_headers = (
            response_data["signedURLDetails"]["uploadURL"],
            response_data["signedURLDetails"]["extensionHeaders"],
        )
    except (ValueError, KeyError) as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error
    try:
        upload_file_to_cloud(
            file_path=archive_path,
            url=upload_url,
            headers=extension_headers,
        )
    except Exception as error:
        raise RoboflowCloudCommandError(
            f"Could not upload shard to Roboflow Data staging."
        ) from error


def upload_file_to_cloud(
    file_path: str,
    url: str,
    headers: Dict[str, str],
) -> None:
    with open(file_path, "rb") as f:
        response = requests.put(url, headers=headers, data=f.read())
        response.raise_for_status()


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def get_batch_count(
    workspace: str,
    batch_id: str,
    api_key: str,
    part_name: Optional[str] = None,
) -> int:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    if part_name is not None:
        params["partName"] = part_name
    try:
        response = requests.get(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/count",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as e:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from e
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `get_batch_count(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is backend-heavy but problem may be caused "
            f"by several reasons - including network connectivity issues on your end "
            f"(or, of course, slow responses on Roboflow API side). Verify connectivity and try again. "
            "You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="get batch count")
    try:
        return response.json()["count"]
    except (ValueError, KeyError) as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error


CONTENT_TYPE_TO_ICON = {
    "images": " 🖼",
    "videos": " 🎬",
    "metadata": " 📋",
    "archives": " 🗃",
    "mixed": " 🎁",
}


def display_batch_details(batch_id: str, api_key: Optional[str]) -> None:
    workspace = get_workspace(api_key=api_key)
    metadata = get_batch_metadata(
        workspace=workspace, batch_id=batch_id, api_key=api_key
    )
    console = Console()
    heading_text = Text(
        f"Staging Batch Overview [id={batch_id}]",
        style="bold grey89 on steel_blue",
        justify="center",
    )
    heading_panel = Panel(heading_text, expand=True, border_style="steel_blue")
    console.print(heading_panel)
    table = Table(show_lines=True, expand=True)
    table.add_column("Property", justify="left", style="cyan", no_wrap=True)
    table.add_column("Value", justify="full", overflow="ellipsis")
    identifier = f"{metadata.display_name} [id={metadata.batch_id}]"
    table.add_row("Name", identifier)
    content_type_icon = CONTENT_TYPE_TO_ICON.get(metadata.batch_content_type, "")
    table.add_row(
        "Type",
        f"[bold green]{metadata.batch_type}[/bold green] (of "
        f"[bold deep_sky_blue1]{metadata.batch_content_type}[/bold deep_sky_blue1]{content_type_icon})",
    )
    table.add_row("Created At", metadata.created_date.strftime("%d %b %Y"))
    is_short_to_expiry = (
        metadata.expiry_date - datetime.now(timezone.utc)
    ) < timedelta(days=3)
    expiry_str = metadata.expiry_date.strftime("%d %b %Y")
    if is_short_to_expiry:
        expiry_str = f"[bold red]{expiry_str}[/bold red]"
    else:
        expiry_str = f"[bold green]{expiry_str}[/bold green]"
    table.add_row("Expiring At", expiry_str)
    if metadata.batch_type in {"sharded-batch", "simple-batch"}:
        batch_count = get_batch_count(
            workspace=workspace,
            batch_id=metadata.batch_id,
            api_key=api_key,
        )
        table.add_row("Files Count", str(batch_count))
    console.print(table)
    if metadata.batch_type == "multipart-batch":
        return display_multipart_batch_details(
            workspace=workspace, metadata=metadata, api_key=api_key, console=console
        )


def display_multipart_batch_details(
    workspace: str,
    metadata: BatchMetadata,
    api_key: str,
    console: Console,
) -> None:
    parts = list_multipart_batch_parts(
        workspace=workspace, batch_id=metadata.batch_id, api_key=api_key
    )
    parts_table_content = []
    for part in parts:
        part_count = get_batch_count(
            workspace=workspace,
            batch_id=metadata.batch_id,
            api_key=api_key,
            part_name=part.part_name,
        )
        icon = CONTENT_TYPE_TO_ICON.get(part.content_type, "❓")
        content_type = (
            f"[bold deep_sky_blue1]{part.content_type}[/bold deep_sky_blue1]{icon}"
        )
        if part.nestedContentType:
            nested_content_type_icon = CONTENT_TYPE_TO_ICON.get(
                part.nestedContentType, "❓"
            )
            content_type = f"{content_type}  (of [bold deep_sky_blue1]{part.nestedContentType}[/bold deep_sky_blue1]{nested_content_type_icon})"
        description = part.part_description or "Not Available"
        parts_table_content.append(
            (part.part_name, description, content_type, str(part_count))
        )
    table = Table(title=f"Parts with content", show_lines=True)
    table.add_column(
        "Name", justify="left", vertical="middle", style="cyan", no_wrap=True
    )
    table.add_column(
        "Description", vertical="middle", justify="left", overflow="ellipsis"
    )
    table.add_column(
        "Content Type", vertical="middle", justify="center", overflow="ellipsis"
    )
    table.add_column(
        "Files Count", vertical="middle", justify="center", overflow="ellipsis"
    )
    for row in parts_table_content:
        table.add_row(*row)
    console.print(table)


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def get_batch_metadata(
    workspace: str,
    batch_id: str,
    api_key: str,
) -> BatchMetadata:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    try:
        response = requests.get(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as e:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from e
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `get_batch_metadata(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is backend-heavy but problem may be caused "
            f"by several reasons - including network connectivity issues on your end "
            f"(or, of course, slow responses on Roboflow API side). Verify connectivity and try again. "
            "You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(response=response, operation_name="list batch content")
    try:
        return BatchMetadata.model_validate(response.json()["batch"])
    except (ValueError, KeyError) as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error


@backoff.on_exception(
    backoff.constant,
    exception=RetryError,
    max_tries=3,
    interval=1,
)
def list_multipart_batch_parts(
    workspace: str,
    batch_id: str,
    api_key: str,
) -> List[MultipartBatchPartMetadata]:
    params = {}
    if api_key is not None:
        params["api_key"] = api_key
    try:
        response = requests.get(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/parts",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as e:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from e
    except Timeout as e:
        raise RetryError(
            f"Timeout error. Could not complete `list_multipart_batch_parts(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is backend-heavy but problem may be caused "
            f"by several reasons - including network connectivity issues on your end "
            f"(or, of course, slow responses on Roboflow API side). Verify connectivity and try again. "
            "You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        ) from e
    handle_response_errors(
        response=response, operation_name="list multipart batch parts"
    )
    try:
        return ListMultipartBatchPartsResponse.model_validate(
            response.json()
        ).batch_parts
    except (ValueError, KeyError) as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error


class DataExportLog:

    @classmethod
    def init(cls, export_dir: str) -> "DataExportLog":
        file_path = os.path.join(export_dir, ".export_log.jsonl")
        if not os.path.exists(file_path):
            file_descriptor = open(file_path, "w+")
        else:
            file_descriptor = open(file_path, "r+")
        log_content = [
            DownloadLogEntry.model_validate(json.loads(line))
            for line in file_descriptor.readlines()
            if len(line.strip()) > 0
        ]
        overwritten_metadata_keys = _find_overwritten_metadata_keys(
            log_content=log_content
        )
        if overwritten_metadata_keys:
            # Logs written before same-named files were told apart may record
            # several files at one path that holds only the last of them. Their
            # lines leave the log before anything is downloaded, so these files
            # count as not exported until each is downloaded again, even if this
            # run is interrupted.
            file_descriptor.close()
            log_content = [
                entry
                for entry in log_content
                if _generate_file_metadata_key(entry.file_metadata)
                not in overwritten_metadata_keys
            ]
            _rewrite_export_log(file_path=file_path, log_content=log_content)
            file_descriptor = open(file_path, "a")
        return cls(
            log_file=file_descriptor,
            log_content=log_content,
            repaired_files_count=len(overwritten_metadata_keys),
        )

    def __init__(
        self,
        log_file: TextIO,
        log_content: List[DownloadLogEntry],
        repaired_files_count: int = 0,
    ):
        self._log_file = log_file
        self._metadata_key2log_entry: Dict[FileMetadataKey, DownloadLogEntry] = {
            _generate_file_metadata_key(element.file_metadata): element
            for element in log_content
        }
        # Archive entries log the directory they were unpacked into, which many
        # archives share by design, so only loose files claim their local path.
        self._path2metadata_key: Dict[str, FileMetadataKey] = {}
        # Logged files that keep their logged path. Several of them share one
        # claim when their paths differ only in case and still are distinct
        # files, as on case-sensitive file systems.
        self._logged_path2metadata_key: Dict[str, FileMetadataKey] = {}
        for metadata_key, entry in self._metadata_key2log_entry.items():
            if _is_archive(file_name=entry.file_metadata.file_name):
                continue
            claim_key = _claim_path_key(path=entry.local_path)
            claiming_key = self._path2metadata_key.setdefault(claim_key, metadata_key)
            claiming_entry = self._metadata_key2log_entry[claiming_key]
            if claiming_key == metadata_key or _are_distinct_files(
                first_path=claiming_entry.local_path, second_path=entry.local_path
            ):
                logged_path_key = _exact_path_key(path=entry.local_path)
                self._logged_path2metadata_key[logged_path_key] = metadata_key

        self._metadata_key2reserved_path: Dict[FileMetadataKey, str] = {}
        self._repaired_files_count = repaired_files_count
        # Counted when the file is exported, not when its name is reserved: a
        # file skipped as already exported is not written to the reserved path.
        self._metadata_keys_with_generated_name: Set[FileMetadataKey] = set()
        self._generated_names_count = 0
        self._lock = Lock()

    @property
    def repaired_files_count(self) -> int:
        """Number of files dropped from the log because others overwrote them."""
        return self._repaired_files_count

    @property
    def generated_names_count(self) -> int:
        """Number of files exported under a generated name since the log was opened."""
        with self._lock:
            return self._generated_names_count

    def is_already_exported(
        self, file_metadata: FileMetadata, override_existing: bool
    ) -> bool:
        with self._lock:
            metadata_key = _generate_file_metadata_key(file_metadata)
            if metadata_key not in self._metadata_key2log_entry:
                return False
            if override_existing:
                return False
            entry = self._metadata_key2log_entry[metadata_key]
            return os.path.exists(entry.local_path)

    def reserve_local_path(
        self, file_metadata: FileMetadata, target_directory: str
    ) -> str:
        """Reserve the local path a loose file of the batch is downloaded to.

        Same as ``reserve_local_paths`` for a single file.

        Args:
            file_metadata (FileMetadata): Metadata of the batch file to download.
            target_directory (str): Directory the file is downloaded into.

        Returns:
            Path to write the file to.

        Raises:
            RoboflowCloudCommandError: If the file name does not name a file inside
                ``target_directory``.
        """
        local_paths = self.reserve_local_paths(
            files_metadata=[file_metadata],
            target_directory=target_directory,
        )

        return local_paths[0]

    def reserve_local_paths(
        self, files_metadata: List[FileMetadata], target_directory: str
    ) -> List[str]:
        """Reserve the local paths loose files of the batch are downloaded to.

        Files keep their own name unless another file with the same name already
        claims it, as when several shards publish ``aggregated_results.csv`` in
        one part. The later file is then stored as ``<shard_id>_<file_name>``,
        prefixed by a number when that is taken too or the file has no shard.
        Generated names also skip files already on disk that the log does not
        assign to the file, so they never replace a file the export did not
        write; a file's own name is used even when such a file holds it.
        Within one call, files take their own names first, in listing order,
        before any generated name, so a file never loses its name to a generated
        one of the same call. Names reserved by earlier calls, as for earlier
        listing pages, stay taken. A file exported before keeps the name it was
        logged with, so re-runs find and override the same files; it is always
        placed in ``target_directory``, even when the log records another
        directory, as after the export directory was copied. Path separators in
        names become ``_``, and generated names are cut to fit the file name
        length limit.

        Args:
            files_metadata (List[FileMetadata]): Metadata of the batch files to
                download, in listing order.
            target_directory (str): Directory the files are downloaded into.

        Returns:
            Paths to write the files to, in the order of ``files_metadata``.
            Reserving the same file again returns the same path.

        Raises:
            RoboflowCloudCommandError: If a file name does not name a file inside
                ``target_directory``.
        """
        with self._lock:
            metadata_keys = [
                _generate_file_metadata_key(file_metadata)
                for file_metadata in files_metadata
            ]
            for file_metadata, metadata_key in zip(files_metadata, metadata_keys):
                if metadata_key in self._metadata_key2reserved_path:
                    continue
                local_path = self._find_listed_local_path(
                    file_metadata=file_metadata,
                    metadata_key=metadata_key,
                    target_directory=target_directory,
                )
                if local_path is not None:
                    self._claim_local_path(
                        local_path=local_path, metadata_key=metadata_key
                    )

            for file_metadata, metadata_key in zip(files_metadata, metadata_keys):
                if metadata_key in self._metadata_key2reserved_path:
                    continue
                local_path = self._find_generated_local_path(
                    file_metadata=file_metadata,
                    metadata_key=metadata_key,
                    target_directory=target_directory,
                )
                self._claim_local_path(local_path=local_path, metadata_key=metadata_key)
                self._metadata_keys_with_generated_name.add(metadata_key)

            local_paths = [
                self._metadata_key2reserved_path[metadata_key]
                for metadata_key in metadata_keys
            ]

        return local_paths

    def _find_listed_local_path(
        self,
        file_metadata: FileMetadata,
        metadata_key: FileMetadataKey,
        target_directory: str,
    ) -> Optional[str]:
        logged_local_path = self._find_logged_local_path(
            metadata_key=metadata_key, target_directory=target_directory
        )
        if logged_local_path is not None:
            return logged_local_path

        local_path = _build_local_path(
            target_directory=target_directory, file_name=file_metadata.file_name
        )
        if not self._is_path_free_for(path=local_path, metadata_key=metadata_key):
            return None

        return local_path

    def _find_generated_local_path(
        self,
        file_metadata: FileMetadata,
        metadata_key: FileMetadataKey,
        target_directory: str,
    ) -> str:
        for file_name in _generate_local_file_names(file_metadata=file_metadata):
            local_path = _build_local_path(
                target_directory=target_directory, file_name=file_name
            )
            if not self._is_path_free_for(path=local_path, metadata_key=metadata_key):
                continue
            # A file on disk that the log does not assign to this file is not
            # the export's to replace. The file's own logged name never gets
            # here: it is reused before names are generated.
            if os.path.lexists(local_path):
                continue

            return local_path

    def _find_logged_local_path(
        self, metadata_key: FileMetadataKey, target_directory: str
    ) -> Optional[str]:
        logged_entry = self._metadata_key2log_entry.get(metadata_key)
        if logged_entry is None:
            return None

        logged_path = logged_entry.local_path
        logged_path_key = _exact_path_key(path=logged_path)
        if self._logged_path2metadata_key.get(logged_path_key) != metadata_key:
            return None

        logged_directory = os.path.dirname(os.path.abspath(logged_path))
        if _is_same_directory(
            first_directory=logged_directory, second_directory=target_directory
        ):
            return logged_path

        # The log was written for another directory, as when an export directory
        # is copied or renamed. Nothing is written there: the file keeps its
        # logged name inside the requested directory, where a copy has it.
        relocated_path = _build_local_path(
            target_directory=target_directory,
            file_name=os.path.basename(logged_path),
        )
        if not self._is_path_free_for(path=relocated_path, metadata_key=metadata_key):
            return None

        return relocated_path

    def _is_path_free_for(self, path: str, metadata_key: FileMetadataKey) -> bool:
        claimed_by = self._path2metadata_key.get(_claim_path_key(path=path))
        return claimed_by is None or claimed_by == metadata_key

    def _claim_local_path(self, local_path: str, metadata_key: FileMetadataKey) -> None:
        self._metadata_key2reserved_path[metadata_key] = local_path
        self._path2metadata_key[_claim_path_key(path=local_path)] = metadata_key

    def denote_export(self, file_metadata: FileMetadata, local_path: str) -> None:
        with self._lock:
            entry = DownloadLogEntry(
                file_metadata=file_metadata,
                local_path=local_path,
            )
            metadata_key = _generate_file_metadata_key(entry.file_metadata)
            self._metadata_key2log_entry[metadata_key] = entry
            if metadata_key in self._metadata_keys_with_generated_name:
                self._metadata_keys_with_generated_name.discard(metadata_key)
                self._generated_names_count += 1
            self._log_file.write(f"{json.dumps(entry.model_dump(by_alias=True))}\n")

    def __del__(self) -> None:
        self._log_file.close()


def _find_overwritten_metadata_keys(
    log_content: List[DownloadLogEntry],
) -> Set[FileMetadataKey]:
    # Several loose files whose latest entries lead to one file: only the last
    # one written survives on disk. Entries logged at one path always do. Paths
    # differing only in case or Unicode form do where the file system takes
    # them for one file, which shows as both leading to the same existing file;
    # where it tells them apart they are distinct, intact files and stay.
    metadata_key2log_entry = {
        _generate_file_metadata_key(entry.file_metadata): entry for entry in log_content
    }
    claim_key2metadata_keys: Dict[str, List[FileMetadataKey]] = {}
    for metadata_key, entry in metadata_key2log_entry.items():
        if _is_archive(file_name=entry.file_metadata.file_name):
            continue
        claim_key = _claim_path_key(path=entry.local_path)
        claim_key2metadata_keys.setdefault(claim_key, []).append(metadata_key)

    overwritten_metadata_keys: Set[FileMetadataKey] = set()
    for metadata_keys in claim_key2metadata_keys.values():
        if len(metadata_keys) < 2:
            continue

        file_identity2metadata_keys: Dict[tuple, List[FileMetadataKey]] = {}
        for metadata_key in metadata_keys:
            file_identity = _identify_local_file(
                metadata_key2log_entry[metadata_key].local_path
            )
            file_identity2metadata_keys.setdefault(file_identity, []).append(
                metadata_key
            )
        for sharing_metadata_keys in file_identity2metadata_keys.values():
            if len(sharing_metadata_keys) > 1:
                overwritten_metadata_keys.update(sharing_metadata_keys)

    return overwritten_metadata_keys


def _identify_local_file(path: str) -> tuple:
    # Paths leading to one existing file share an identity, as `os.path.samefile`
    # tells. A missing file is identified by its path alone.
    try:
        file_status = os.stat(path)
    except OSError:
        file_identity = ("path", _exact_path_key(path=path))
        return file_identity

    file_identity = ("file", file_status.st_dev, file_status.st_ino)

    return file_identity


def _rewrite_export_log(file_path: str, log_content: List[DownloadLogEntry]) -> None:
    # Replace the log atomically so a crash leaves either the old or the new log.
    # The temporary file gets a fresh, unpredictable name, so concurrent repairs
    # do not share it and a file planted under a known name is never written.
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=os.path.dirname(file_path), prefix=".export_log.", suffix=".tmp"
    )
    try:
        with os.fdopen(file_descriptor, "w") as temporary_file:
            for entry in log_content:
                temporary_file.write(f"{json.dumps(entry.model_dump(by_alias=True))}\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        shutil.copymode(file_path, temporary_path)
        os.replace(temporary_path, file_path)
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def _generate_file_metadata_key(file_metadata: FileMetadata) -> FileMetadataKey:
    file_metadata_key = (
        file_metadata.file_name,
        file_metadata.part_name,
        file_metadata.shard_id,
    )

    return file_metadata_key


def _generate_local_file_names(
    file_metadata: FileMetadata,
) -> Generator[str, None, None]:
    # Prefixes, not suffixes, keep the extension of the file intact.
    yield file_metadata.file_name

    base_name = file_metadata.file_name
    if file_metadata.shard_id is not None:
        base_name = f"{file_metadata.shard_id}_{file_metadata.file_name}"
        yield _fit_file_name(prefix="", file_name=base_name)

    counter = 1
    while True:
        yield _fit_file_name(prefix=f"{counter}_", file_name=base_name)
        counter += 1


def _fit_file_name(prefix: str, file_name: str) -> str:
    # File systems commonly limit a file name to 255 bytes. A longer generated
    # name loses the end of its stem, keeping the prefix that makes it unique
    # and the extension; when even those do not fit, the name is cut at the limit.
    fitted_name = f"{prefix}{file_name}"
    if len(fitted_name.encode("utf-8")) <= MAX_FILE_NAME_BYTES:
        return fitted_name

    stem, extension = os.path.splitext(file_name)
    stem_bytes_limit = (
        MAX_FILE_NAME_BYTES
        - len(prefix.encode("utf-8"))
        - len(extension.encode("utf-8"))
    )
    if stem_bytes_limit < 1:
        fitted_name = _truncate_to_bytes(fitted_name, bytes_limit=MAX_FILE_NAME_BYTES)
        return fitted_name

    truncated_stem = _truncate_to_bytes(stem, bytes_limit=stem_bytes_limit)
    fitted_name = f"{prefix}{truncated_stem}{extension}"

    return fitted_name


def _truncate_to_bytes(text: str, *, bytes_limit: int) -> str:
    # Dropping an incomplete trailing sequence keeps the result valid UTF-8.
    truncated_text = text.encode("utf-8")[:bytes_limit].decode("utf-8", errors="ignore")

    return truncated_text


def _build_local_path(target_directory: str, file_name: str) -> str:
    # Only what separates paths on this system is replaced, so a name such as
    # `a\b.csv` stays as it is where a backslash is an ordinary character.
    safe_file_name = file_name
    for separator in (os.sep, os.altsep):
        if separator is not None:
            safe_file_name = safe_file_name.replace(separator, "_")
    local_path = os.path.join(target_directory, safe_file_name)
    local_directory = os.path.dirname(_claim_path_key(path=local_path))
    if local_directory != _claim_path_key(path=target_directory):
        raise RoboflowCloudCommandError(
            f"Batch file name {file_name!r} does not name a file inside the export "
            f"directory {target_directory}."
        )

    return local_path


# Two keys identify a local path, and they differ in case and Unicode form
# handling on purpose. Do not merge them.


def _exact_path_key(path: str) -> str:
    # Keeps case and Unicode form wherever the system does. It tells which
    # logged files were written to the very same path, and which logged file
    # owns a path: files whose paths differ only in case are distinct, intact
    # files on case-sensitive file systems.
    exact_path_key = os.path.normcase(os.path.abspath(path))

    return exact_path_key


def _claim_path_key(path: str) -> str:
    # Always case-folded and in one Unicode form. It decides which path a file
    # may take: names differing only in case, or in spelling a character as one
    # code point or as a letter plus combining marks, must not be handed out
    # together, as they are one file on the file systems that macOS and Windows
    # use by default. Decomposing before and after folding follows Unicode
    # canonical caseless matching.
    decomposed_path = unicodedata.normalize("NFD", _exact_path_key(path=path))
    claim_path_key = unicodedata.normalize("NFD", decomposed_path.casefold())

    return claim_path_key


def _is_same_directory(first_directory: str, second_directory: str) -> bool:
    # Spelling decides only when it is exactly the same: directories differing
    # in case are two directories on case-sensitive file systems. Otherwise the
    # file system tells whether both lead to one existing directory.
    first_directory_key = _exact_path_key(path=first_directory)
    if first_directory_key == _exact_path_key(path=second_directory):
        return True

    try:
        is_same_directory = os.path.samefile(first_directory, second_directory)
    except OSError:
        is_same_directory = False

    return is_same_directory


def _are_distinct_files(first_path: str, second_path: str) -> bool:
    # Paths differing only in case or Unicode form name two files only where
    # the file system tells them apart: there, both can exist without being
    # the same file.
    first_exists = os.path.exists(first_path)
    second_exists = os.path.exists(second_path)
    if not first_exists and not second_exists:
        return False

    if first_exists != second_exists:
        return True

    are_distinct_files = not os.path.samefile(first_path, second_path)

    return are_distinct_files


def _is_archive(file_name: str) -> bool:
    return file_name.endswith(".tar.gz") or file_name.endswith(".tar")


def export_data(
    batch_id: str,
    api_key: str,
    target_directory: str,
    part_names: Optional[Set[str]] = None,
    override_existing: bool = False,
) -> None:
    workspace = get_workspace(api_key=api_key)
    metadata = get_batch_metadata(
        workspace=workspace, batch_id=batch_id, api_key=api_key
    )
    if metadata.batch_type == "multipart-batch":
        return export_multipart_batch(
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            target_directory=target_directory,
            selected_part_names=part_names,
            override_existing=override_existing,
        )
    if part_names is not None:
        raise ValueError(
            f"Requested listing of parts {part_names}, but batch is not multipart-batch."
        )
    return export_simple_batch(
        workspace=workspace,
        batch_id=batch_id,
        api_key=api_key,
        target_directory=target_directory,
        override_existing=override_existing,
    )


def export_multipart_batch(
    workspace: str,
    batch_id: str,
    api_key: str,
    target_directory: str,
    selected_part_names: Optional[Set[str]] = None,
    override_existing: bool = False,
) -> None:
    parts = list_multipart_batch_parts(
        workspace=workspace, batch_id=batch_id, api_key=api_key
    )
    os.makedirs(target_directory, exist_ok=True)
    export_log = DataExportLog.init(export_dir=target_directory)
    _report_repaired_export_log(export_log=export_log)
    for part in parts:
        if (
            selected_part_names is not None
            and part.part_name not in selected_part_names
        ):
            continue
        export_part(
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            target_directory=target_directory,
            part_name=part.part_name,
            export_log=export_log,
            override_existing=override_existing,
        )
    _report_generated_file_names(export_log=export_log)


def export_simple_batch(
    workspace: str,
    batch_id: str,
    api_key: str,
    target_directory: str,
    override_existing: bool = False,
) -> None:
    os.makedirs(target_directory, exist_ok=True)
    total_files = get_batch_count(
        workspace=workspace, batch_id=batch_id, api_key=api_key
    )
    export_log = DataExportLog.init(export_dir=target_directory)
    _report_repaired_export_log(export_log=export_log)
    with Progress() as progress_bar:
        task = progress_bar.add_task(
            f"Downloading {total_files} files...", total=total_files
        )
        next_page_token = None
        while True:
            listing_page = get_one_page_of_batch_content(
                workspace=workspace,
                batch_id=batch_id,
                api_key=api_key,
                next_page_token=next_page_token,
            )
            next_page_token = listing_page.next_page_token
            pull_batch_elements_to_directory(
                files_metadata=listing_page.files_metadata,
                target_directory=target_directory,
                progress_bar=progress_bar,
                task=task,
                export_log=export_log,
                override_existing=override_existing,
            )
            if next_page_token is None:
                break
    _report_generated_file_names(export_log=export_log)
    return None


def _report_repaired_export_log(export_log: DataExportLog) -> None:
    files_count = export_log.repaired_files_count
    if files_count == 0:
        return None

    print(
        f"Found {files_count} files recorded at a local path shared with another "
        f"file in the log of a previous export. Each of them overwrote the "
        f"previous one, so they will be downloaded again."
    )
    return None


def _report_generated_file_names(export_log: DataExportLog) -> None:
    files_count = export_log.generated_names_count
    if files_count == 0:
        return None

    subject = "file shares its name" if files_count == 1 else "files share their name"
    print(
        f"{files_count} {subject} with another file of the same directory and "
        f"got a distinct local name (`<shard_id>_<file_name>` or "
        f"`<number>_<file_name>`) to keep every file."
    )
    return None


def export_part(
    workspace: str,
    batch_id: str,
    api_key: str,
    target_directory: str,
    part_name: str,
    export_log: DataExportLog,
    override_existing: bool,
) -> None:
    part_target_directory = os.path.join(target_directory, part_name)
    os.makedirs(part_target_directory, exist_ok=True)
    total_files = get_batch_count(
        workspace=workspace,
        batch_id=batch_id,
        api_key=api_key,
        part_name=part_name,
    )
    with Progress() as progress_bar:
        task = progress_bar.add_task(
            f"Downloading part {part_name} - {total_files} files...", total=total_files
        )
        next_page_token = None
        while True:
            listing_page = get_one_page_of_batch_content(
                workspace=workspace,
                batch_id=batch_id,
                api_key=api_key,
                next_page_token=next_page_token,
                part_name=part_name,
            )
            next_page_token = listing_page.next_page_token
            pull_batch_elements_to_directory(
                files_metadata=listing_page.files_metadata,
                target_directory=part_target_directory,
                progress_bar=progress_bar,
                task=task,
                export_log=export_log,
                override_existing=override_existing,
            )
            if next_page_token is None:
                break
    return None


def pull_batch_elements_to_directory(
    files_metadata: List[FileMetadata],
    target_directory: str,
    progress_bar: Progress,
    task: TaskID,
    export_log: DataExportLog,
    override_existing: bool,
) -> None:
    # Paths are reserved here, in listing order, so the layout does not depend
    # on which download thread runs first.
    loose_files_indices = [
        index
        for index, file_metadata in enumerate(files_metadata)
        if not _is_archive(file_name=file_metadata.file_name)
    ]
    loose_files_local_paths = export_log.reserve_local_paths(
        files_metadata=[files_metadata[index] for index in loose_files_indices],
        target_directory=target_directory,
    )
    local_paths: List[Optional[str]] = [None] * len(files_metadata)
    for index, local_path in zip(loose_files_indices, loose_files_local_paths):
        local_paths[index] = local_path

    pull_batch_element_to_directory_closure = partial(
        _pull_reserved_batch_element_to_directory,
        target_directory=target_directory,
        export_log=export_log,
        override_existing=override_existing,
    )
    with ThreadPool(processes=MAX_DOWNLOAD_THREADS) as pool:
        for _ in pool.imap(
            pull_batch_element_to_directory_closure,
            zip(files_metadata, local_paths),
        ):
            progress_bar.update(task, advance=1)
    return None


def _pull_reserved_batch_element_to_directory(
    file_metadata_and_local_path: Tuple[FileMetadata, Optional[str]],
    target_directory: str,
    export_log: DataExportLog,
    override_existing: bool,
) -> None:
    file_metadata, local_path = file_metadata_and_local_path
    pull_batch_element_to_directory(
        file_metadata=file_metadata,
        target_directory=target_directory,
        export_log=export_log,
        override_existing=override_existing,
        local_path=local_path,
    )


def pull_batch_element_to_directory(
    file_metadata: FileMetadata,
    target_directory: str,
    export_log: DataExportLog,
    override_existing: bool,
    local_path: Optional[str] = None,
) -> None:
    if export_log.is_already_exported(
        file_metadata=file_metadata,
        override_existing=override_existing,
    ):
        return None
    if not _is_archive(file_name=file_metadata.file_name):
        if local_path is None:
            local_path = export_log.reserve_local_path(
                file_metadata=file_metadata,
                target_directory=target_directory,
            )
        result_path = pull_file_to_directory(
            url=file_metadata.download_url,
            target_directory=os.path.dirname(local_path),
            file_name=os.path.basename(local_path),
        )
        export_log.denote_export(file_metadata=file_metadata, local_path=result_path)
        return None
    with tempfile.TemporaryDirectory() as tmp_dir:
        download_and_unpack_archive(
            url=file_metadata.download_url,
            file_name=file_metadata.file_name,
            pull_dir=tmp_dir,
            target_dir=target_directory,
        )
        export_log.denote_export(
            file_metadata=file_metadata, local_path=target_directory
        )
        return None


@backoff.on_exception(
    backoff.constant,
    exception=Exception,
    max_tries=3,
    interval=1,
)
def pull_file_to_directory(url: str, target_directory: str, file_name: str) -> str:
    response = requests.get(url, stream=True, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    target_path = os.path.join(target_directory, file_name)
    # The content is streamed to a temporary file next to the target and moved
    # over it once complete, so a failed or interrupted download leaves neither
    # a partial file at the target path nor a changed previous file. The
    # temporary file is opened like any new file, not with `tempfile.mkstemp`,
    # so the result gets the usual permissions instead of private ones.
    temporary_path = os.path.join(target_directory, f".{uuid4().hex}.part")
    try:
        with open(temporary_path, "xb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        if os.path.isfile(target_path):
            shutil.copymode(target_path, temporary_path)
        os.replace(temporary_path, target_path)
    except BaseException:
        if os.path.lexists(temporary_path):
            os.remove(temporary_path)
        raise

    return target_path


def download_and_unpack_archive(
    url: str, file_name: str, pull_dir: str, target_dir: str
) -> None:
    archive_path = pull_file_to_directory(
        url=url,
        file_name=file_name,
        target_directory=pull_dir,
    )
    is_compressed_archive = file_name.endswith(".tar.gz")
    mode = "r"
    if is_compressed_archive:
        mode = "r:gz"
    with tarfile.open(archive_path, mode) as tar_file:
        for member in tar_file.getmembers():
            tar_file.extract(member, target_dir)


def list_ingest_details(
    batch_id: str,
    api_key: str,
    output_file: Optional[str] = None,
    page_size: Optional[int] = None,
) -> None:
    workspace = get_workspace(api_key=api_key)
    if output_file:
        saver = MetadataSaver.init(file_path=output_file)
        on_new_metadata = saver.save_metadata
    else:
        on_new_metadata = lambda m: print(m.model_dump())
    for shard_details in iterate_through_batch_shards_statuses(
        workspace=workspace,
        batch_id=batch_id,
        api_key=api_key,
        page_size=page_size,
    ):
        on_new_metadata(shard_details)


def list_batch_shards_statuses(
    workspace: str,
    batch_id: str,
    api_key: str,
    page_size: Optional[int] = None,
) -> List[ShardDetails]:
    return list(
        iterate_through_batch_shards_statuses(
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            page_size=page_size,
        )
    )


def iterate_through_batch_shards_statuses(
    workspace: str,
    batch_id: str,
    api_key: str,
    page_size: Optional[int] = None,
) -> Generator[ShardDetails, None, None]:
    next_page_token = None
    while True:
        page = get_one_page_of_batch_shards_statuses(
            workspace=workspace,
            batch_id=batch_id,
            api_key=api_key,
            page_size=page_size,
            next_page_token=next_page_token,
        )
        yield from page.shards
        next_page_token = page.next_page_token
        if next_page_token is None:
            return None


def get_one_page_of_batch_shards_statuses(
    workspace: str,
    batch_id: str,
    api_key: str,
    page_size: Optional[int] = None,
    next_page_token: Optional[str] = None,
) -> PageOfBatchShardsStatuses:
    params = {"api_key": api_key}
    if page_size:
        params["pageSize"] = page_size
    if next_page_token:
        params["nextPageToken"] = next_page_token
    try:
        response = requests.get(
            f"{API_BASE_URL}/data-staging/v1/external/{workspace}/batches/{batch_id}/shards",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
    except (ConnectionError, requests.exceptions.ConnectionError) as e:
        raise RetryError(
            f"Connectivity error. Try reaching Roboflow API in browser: {API_BASE_URL}"
        ) from e
    except Timeout:
        raise RetryError(
            f"Timeout error. Could not complete `get_one_page_of_batch_shards_statuses(...)` operation "
            f"within {REQUEST_TIMEOUT} seconds. This operation is backend-heavy, but problem may be caused by several "
            f"reasons - including network connectivity issues on your end (or, of course, slow responses on Roboflow "
            f"API side). Verify connectivity and try again. You may also set `ROBOFLOW_API_REQUEST_TIMEOUT` env "
            f"variable to larger value (in seconds) via `export ROBOFLOW_API_REQUEST_TIMEOUT=120` for example to "
            f"set timeout to 2 minutes. If the problem persists - contact Roboflow support."
        )
    handle_response_errors(response=response, operation_name="list batch shards")
    try:
        return PageOfBatchShardsStatuses.model_validate(response.json())
    except ValueError as error:
        raise RFAPICallError("Could not decode Roboflow API response.") from error


def _parse_bucket_path(bucket_path: str) -> Tuple[str, Optional[str]]:
    """
    Parse bucket path to extract base path and glob pattern.

    Examples:
        "s3://bucket/path/**/*.jpg" -> ("s3://bucket/path/", "**/*.jpg")
        "s3://bucket/path/" -> ("s3://bucket/path/", None)
        "gs://bucket/" -> ("gs://bucket/", None)
    """
    has_glob = any(char in bucket_path for char in ["*", "?", "[", "]"])

    if not has_glob:
        return bucket_path, None

    parts = bucket_path.split("/")
    for i in range(len(parts) - 1, -1, -1):
        if any(char in parts[i] for char in ["*", "?", "[", "]"]):
            continue
        base_path = "/".join(parts[: i + 1]) + "/"
        glob_pattern = "/".join(parts[i + 1 :])
        return base_path, glob_pattern

    return bucket_path, None


def _get_fs_kwargs(protocol: Optional[str] = None) -> dict:
    """
    Get filesystem kwargs from environment variables for cloud storage authentication.

    Only passes kwargs when necessary to override defaults or enable special features.
    Most credentials are auto-detected by fsspec from standard environment variables:
    - s3fs: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN, ~/.aws/*
    - gcsfs: GOOGLE_APPLICATION_CREDENTIALS, ~/.config/gcloud/*, GCP metadata
    - adlfs: Must pass explicitly (no auto-detection)

    Args:
        protocol: Cloud storage protocol (s3, gs, az, etc.). If None, returns all kwargs.

    Returns:
        Dictionary of kwargs to pass to fsspec.filesystem()
    """
    kwargs = {}

    # AWS S3 and S3-compatible (e.g., Cloudflare R2)
    if protocol in (None, "s3"):
        # Only pass endpoint_url for S3-compatible services (R2, MinIO, etc.)
        # Must be passed as direct parameter, not in client_kwargs
        endpoint_url = os.getenv("AWS_ENDPOINT_URL")
        if endpoint_url:
            kwargs["endpoint_url"] = endpoint_url

            # For S3-compatible services, also pass region if specified
            # This is crucial for services like Cloudflare R2 that use 'auto' region
            aws_region = os.getenv("AWS_REGION")
            if aws_region:
                kwargs["client_kwargs"] = {"region_name": aws_region}

        # Only pass profile to override default credential chain
        aws_profile = os.getenv("AWS_PROFILE")
        if aws_profile:
            kwargs["profile"] = aws_profile

    # Google Cloud Storage - gcsfs auto-detects GOOGLE_APPLICATION_CREDENTIALS
    # No kwargs needed unless using service account JSON directly
    # if protocol in (None, "gs", "gcs"):
    #     pass  # Let gcsfs auto-detect credentials

    # Azure Blob Storage - adlfs does NOT auto-detect, must pass explicitly
    # Support both adlfs convention and Azure CLI standard naming
    if protocol in (None, "az", "abfs", "azure"):
        # Account name: try adlfs convention first, fall back to Azure CLI standard
        azure_account = os.getenv("AZURE_STORAGE_ACCOUNT_NAME") or os.getenv(
            "AZURE_STORAGE_ACCOUNT"
        )

        # Account key: try adlfs convention first, fall back to Azure CLI standard
        azure_key = os.getenv("AZURE_STORAGE_ACCOUNT_KEY") or os.getenv(
            "AZURE_STORAGE_KEY"
        )

        # SAS token: same name in both conventions
        azure_sas_token = os.getenv("AZURE_STORAGE_SAS_TOKEN")

        if azure_account:
            kwargs["account_name"] = azure_account

        # Prefer SAS token over account key (more secure, time-limited)
        if azure_sas_token:
            kwargs["sas_token"] = azure_sas_token
        elif azure_key:
            kwargs["account_key"] = azure_key

    return kwargs


def _match_glob_pattern(path: str, pattern: str) -> bool:
    """
    Match a file path against a glob pattern.

    Supports minimal glob syntax (like fsspec):
    - ** : Recursive match (any number of directories, including zero)
    - *  : Wildcard match (any characters in single segment)
    - Literal strings

    Args:
        path: File path to check
        pattern: Glob pattern (e.g., '**/*.jpg', '2024-*/*.png')

    Returns:
        True if path matches pattern
    """
    import re

    # Convert glob pattern to regex
    pattern_parts = pattern.split("/")
    regex_parts = []

    i = 0
    while i < len(pattern_parts):
        part = pattern_parts[i]

        if part == "**":
            # ** matches zero or more path segments
            # If it's at the start and followed by more parts, it's optional
            if i == 0 and i + 1 < len(pattern_parts):
                # Make preceding path optional: either nothing or anything/
                regex_parts.append("(?:.*/)?")
            else:
                # Match any path segments
                regex_parts.append(".*")
            i += 1
        elif "*" in part:
            # * matches any characters except /
            part_regex = re.escape(part).replace(r"\*", "[^/]*")
            regex_parts.append(part_regex)
            i += 1
        else:
            # Literal match
            regex_parts.append(re.escape(part))
            i += 1

    # Join with / but handle ** specially (already includes separator in regex)
    regex_pattern = ""
    for j, part in enumerate(regex_parts):
        if j > 0 and not regex_parts[j - 1].endswith(")?"):
            regex_pattern += "/"
        regex_pattern += part

    regex_pattern += "$"
    return re.match(regex_pattern, path) is not None


def _list_and_filter_files_streaming(
    fs,
    base_path: str,
    glob_pattern: Optional[str],
    extensions: List[str],
) -> Generator[str, None, None]:
    """
    Stream files from cloud storage.

    Uses fs.walk() for streaming instead of fs.glob() for blocking.
    Progress tracking is handled by the consuming function.

    Args:
        fs: fsspec filesystem instance
        base_path: Base cloud path (e.g., 's3://bucket/path/')
        glob_pattern: Optional glob pattern (e.g., '**/*.jpg'), uses None for all
        extensions: List of file extensions to filter (e.g., ['jpg', 'png'])

    Yields:
        File paths matching the pattern and extensions

    Raises:
        FileNotFoundError: If bucket/path doesn't exist
        PermissionError: If access is denied
        Exception: Other fsspec errors
    """
    protocol = base_path.split("://")[0]
    base_without_protocol = base_path.split("://", 1)[1].rstrip("/")

    # Validate bucket/path exists before walking
    # This catches silent failures where fs.walk() would return empty
    try:
        # Try to check if path exists - this will raise proper errors
        # for wrong region, missing bucket, permission denied, etc.
        if not fs.exists(base_path):
            raise FileNotFoundError(
                f"Cloud storage path does not exist: {base_path}\n"
                f"Possible causes:\n"
                f"  - Bucket doesn't exist\n"
                f"  - Wrong region configured\n"
                f"  - Path doesn't exist in bucket\n"
                f"Check your bucket name and region settings."
            )
    except FileNotFoundError:
        raise  # Re-raise our custom error
    except Exception as e:
        # fs.exists() can raise various errors
        raise Exception(
            f"Failed to access cloud storage path: {base_path}\n"
            f"Error: {type(e).__name__}: {str(e)}\n"
            f"Possible causes:\n"
            f"  - Invalid credentials (check AWS_PROFILE, AWS_ACCESS_KEY_ID, etc.)\n"
            f"  - Wrong region (check AWS_DEFAULT_REGION or endpoint URL)\n"
            f"  - Permission denied (check bucket permissions)\n"
            f"  - Network connectivity issues"
        ) from e

    for root, dirs, files in fs.walk(base_path):
        # Remove protocol from root for pattern matching
        root_path = root
        if root.startswith(f"{protocol}://"):
            root_path = root.split("://", 1)[1]

        for fname in files:
            # Check extension first (fast filter)
            if not any(fname.lower().endswith(f".{ext.lower()}") for ext in extensions):
                continue

            # Build full path for pattern matching
            if root_path == base_without_protocol:
                relative_path = fname
            else:
                relative_path = (
                    f"{root_path.removeprefix(base_without_protocol + '/')}/{fname}"
                )

            # Check glob pattern if specified
            if glob_pattern and not _match_glob_pattern(relative_path, glob_pattern):
                continue

            # Yield full path with protocol
            full_path = (
                f"{root}/{fname}"
                if root.startswith(f"{protocol}://")
                else f"{protocol}://{root}/{fname}"
            )
            yield full_path


def _generate_presigned_urls_parallel(
    fs,
    file_paths_generator: Generator[str, None, None],
    base_path: str,
    expiration_seconds: int,
) -> List[dict]:
    """
    Generate presigned URLs concurrently while discovering files.

    Uses producer-consumer pattern with Queue:
    - Producer: Feeds files from generator into queue
    - Consumers: Worker threads generate URLs from queue
    - Both operations happen simultaneously with merged progress bar
      showing "Discovered X files Y URLs generated"

    Args:
        fs: fsspec filesystem instance
        file_paths_generator: Generator yielding file paths
        base_path: Base cloud path for protocol extraction
        expiration_seconds: URL expiration time in seconds

    Returns:
        List of dicts with 'name' and 'url' keys
    """
    import multiprocessing
    import traceback
    from queue import Queue
    from threading import Thread

    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn

    protocol = base_path.split("://")[0]
    file_queue = Queue(maxsize=0)  # Unlimited queue for continuous listing
    exception_queue = Queue()  # Thread-safe error collection
    results = []
    results_lock = Lock()

    # Sentinel to signal end of queue
    DONE = object()

    def generate_url(file_path: str) -> dict:
        """Worker function to generate presigned URL"""
        # Ensure file path has protocol prefix
        if not file_path.startswith(f"{protocol}://"):
            file_path = f"{protocol}://{file_path}"

        # Special handling for Azure with SAS token
        # When authenticated with SAS token, fs.sign() fails because it needs account_key
        # Instead, use the existing SAS token (ignoring expiration_seconds parameter)
        if (
            protocol in ("az", "abfs", "azure")
            and hasattr(fs, "sas_token")
            and fs.sas_token
        ):
            # Use adlfs built-in utilities to construct URL with existing SAS token
            path_without_protocol = file_path.split("://", 1)[1]
            container, blob, _ = fs.split_path(path_without_protocol)
            blob = blob.lstrip("/")  # Remove leading slash from blob if present
            presigned_url = f"{fs.account_url}/{container}/{blob}{fs.sas_token}"
        else:
            # S3, GCS, Azure with account_key - use fs.sign()
            presigned_url = fs.sign(file_path, expiration=expiration_seconds)

        file_name = file_path.split("/")[-1]

        return {"name": file_name, "url": presigned_url}

    discovered_count = [0]  # Use list for mutability in closure
    processed_count = [0]

    def update_progress_display(progress, task_id):
        """Update single progress bar with both counts"""
        desc = f"[cyan]Discovered {discovered_count[0]} files in {base_path} [green]{processed_count[0]} URLs generated"
        progress.update(task_id, description=desc)

    def producer(generator, queue, progress, task_id, exception_queue):
        """Feed files from generator into queue"""
        try:
            for file_path in generator:
                queue.put(file_path)
                discovered_count[0] += 1
                update_progress_display(progress, task_id)
        except Exception as e:
            # Capture any errors from fs.walk() or file discovery
            error_info = {
                "error": e,
                "traceback": traceback.format_exc(),
                "context": "File discovery (fs.walk)",
                "base_path": base_path,
            }
            exception_queue.put(error_info)
        finally:
            # Signal completion to all workers (even if error occurred)
            num_workers = min(multiprocessing.cpu_count() * 2, 8)
            for _ in range(num_workers):
                queue.put(DONE)

    def consumer(queue, progress, task_id, exception_queue):
        """Process files from queue and generate URLs"""
        while True:
            file_path = queue.get()

            if file_path is DONE:
                queue.task_done()
                break

            try:
                result = generate_url(file_path)
                with results_lock:
                    results.append(result)
                    processed_count[0] += 1
                update_progress_display(progress, task_id)
            except Exception as e:
                # Capture errors from fs.sign() or URL generation
                error_info = {
                    "error": e,
                    "traceback": traceback.format_exc(),
                    "context": "Presigned URL generation (fs.sign)",
                    "file_path": file_path,
                }
                exception_queue.put(error_info)
            finally:
                queue.task_done()

    # Concurrent processing with single merged progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
    ) as progress:
        task = progress.add_task(f"[cyan]Discovering files in {base_path}", total=None)

        # Start producer thread
        producer_thread = Thread(
            target=producer,
            args=(file_paths_generator, file_queue, progress, task, exception_queue),
        )
        producer_thread.start()

        # Start consumer threads
        num_workers = min(multiprocessing.cpu_count() * 2, 8)  # 2x CPU cores, max 8

        consumer_threads = []
        for _ in range(num_workers):
            t = Thread(
                target=consumer, args=(file_queue, progress, task, exception_queue)
            )
            t.start()
            consumer_threads.append(t)

        # Wait for producer to finish
        producer_thread.join()

        # Wait for all items to be processed
        file_queue.join()

        # Wait for all consumer threads to finish
        for t in consumer_threads:
            t.join()

    # Check if any errors occurred during processing
    if not exception_queue.empty():
        errors = []
        while not exception_queue.empty():
            errors.append(exception_queue.get())

        # Report the first error with full context
        first_error = errors[0]
        error_msg = (
            f"Cloud storage error during {first_error['context']}:\n"
            f"Error: {type(first_error['error']).__name__}: {str(first_error['error'])}\n"
        )

        # Add context-specific details
        if "base_path" in first_error:
            error_msg += f"Base path: {first_error['base_path']}\n"
        if "file_path" in first_error:
            error_msg += f"File: {first_error['file_path']}\n"

        # If multiple errors, mention it
        if len(errors) > 1:
            error_msg += f"\n(Plus {len(errors) - 1} additional error(s))"

        # Re-raise the original exception with enhanced context
        raise type(first_error["error"])(error_msg) from first_error["error"]

    return results


def create_images_batch_from_cloud_storage(
    bucket_path: str,
    batch_id: str,
    api_key: str,
    batch_name: Optional[str] = None,
    ingest_id: Optional[str] = None,
    notifications_url: Optional[str] = None,
    notification_categories: Optional[List[str]] = None,
    presign_expiration_seconds: int = 86400,
) -> None:
    """
    Create image batch from cloud storage by generating presigned URLs.

    Args:
        bucket_path: Cloud path with optional glob pattern (e.g., 's3://bucket/**/*.jpg')
        batch_id: Batch identifier
        api_key: Roboflow API key
        presign_expiration_seconds: Presigned URL expiration time (default: 24 hours)

    Internally calls trigger_images_references_ingest with generated presigned URLs.
    """
    try:
        import fsspec
    except ImportError:
        raise ImportError(
            "Cloud storage support requires additional dependencies. "
            "Install with: pip install 'inference-cli[cloud-storage]'"
        )

    base_path, glob_pattern = _parse_bucket_path(bucket_path)
    protocol = base_path.split("://")[0]
    fs = fsspec.filesystem(protocol, **_get_fs_kwargs(protocol))

    # Stream and filter image files with progress
    image_files_generator = _list_and_filter_files_streaming(
        fs, base_path, glob_pattern, IMAGES_EXTENSIONS
    )

    # Generate presigned URLs in parallel (consumes generator and shows progress)
    references = _generate_presigned_urls_parallel(
        fs, image_files_generator, base_path, presign_expiration_seconds
    )

    if len(references) == 0:
        pattern_desc = glob_pattern if glob_pattern else "all image files"
        raise ValueError(
            f"No image files found matching pattern: {pattern_desc} in {base_path}\n"
            f"Supported extensions: {', '.join(IMAGES_EXTENSIONS)}\n"
            f"Note: If you're getting connection errors, check your cloud credentials and network access."
        )

    if len(references) > MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST:
        num_chunks = (
            len(references) + MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST - 1
        ) // MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST
        print(
            f"Files will be split into {num_chunks} chunks of up to {MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST} files each"
        )

    workspace = get_workspace(api_key=api_key)

    # Split into batches if needed
    ingest_parts = list(
        create_batches(
            sequence=references, batch_size=MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST
        )
    )
    if len(ingest_parts) > 1:
        print(
            f"Your ingest exceeds {MAX_IMAGE_REFERENCES_IN_INGEST_REQUEST} files - we split the ingest "
            f"into {len(ingest_parts)} chunks."
        )

    # Trigger ingest for each batch
    for batch_references in ingest_parts:
        response = trigger_images_references_ingest(
            workspace=workspace,
            batch_id=batch_id,
            references=batch_references,
            api_key=api_key,
            ingest_id=ingest_id,
            batch_name=batch_name,
            notifications_url=notifications_url,
            notification_categories=notification_categories,
        )
        print(f"Ingest triggered. Ingest ID: {response.ingest_id}")

    if notifications_url:
        print(f"Monitor updates that will be sent to: {notifications_url}")
        print(
            f"You can also use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` command "
            f"to check progress."
        )
    else:
        print(
            f"Use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` "
            "command to watch the ingest progress. If you want automated updates - use `--notifications-url` option "
            "of this command."
        )


def create_videos_batch_from_cloud_storage(
    bucket_path: str,
    batch_id: str,
    api_key: str,
    batch_name: Optional[str] = None,
    ingest_id: Optional[str] = None,
    notifications_url: Optional[str] = None,
    notification_categories: Optional[List[str]] = None,
    presign_expiration_seconds: int = 86400,
) -> None:
    """
    Create video batch from cloud storage by generating presigned URLs.

    Args:
        bucket_path: Cloud path with optional glob pattern (e.g., 's3://bucket/**/*.mp4')
        batch_id: Batch identifier
        api_key: Roboflow API key
        presign_expiration_seconds: Presigned URL expiration time (default: 24 hours)

    Internally calls trigger_videos_references_ingest with generated presigned URLs.
    """
    try:
        import fsspec
    except ImportError:
        raise ImportError(
            "Cloud storage support requires additional dependencies. "
            "Install with: pip install 'inference-cli[cloud-storage]'"
        )

    base_path, glob_pattern = _parse_bucket_path(bucket_path)
    protocol = base_path.split("://")[0]
    fs = fsspec.filesystem(protocol, **_get_fs_kwargs(protocol))

    # Stream and filter video files with progress
    video_files_generator = _list_and_filter_files_streaming(
        fs, base_path, glob_pattern, VIDEOS_EXTENSIONS
    )

    # Generate presigned URLs in parallel (consumes generator and shows progress)
    references = _generate_presigned_urls_parallel(
        fs, video_files_generator, base_path, presign_expiration_seconds
    )

    if len(references) == 0:
        pattern_desc = glob_pattern if glob_pattern else "all video files"
        raise ValueError(
            f"No video files found matching pattern: {pattern_desc} in {base_path}\n"
            f"Supported extensions: {', '.join(VIDEOS_EXTENSIONS)}\n"
            f"Note: If you're getting connection errors, check your cloud credentials and network access."
        )

    print(f"Found {len(references)} video files")
    if len(references) > SUGGESTED_MAX_VIDEOS_IN_BATCH:
        print(
            f"Warning: Found {len(references)} videos. Suggested max is {SUGGESTED_MAX_VIDEOS_IN_BATCH} videos per batch."
        )

    workspace = get_workspace(api_key=api_key)

    # Trigger ingest directly with the list of references
    response = trigger_videos_references_ingest(
        workspace=workspace,
        batch_id=batch_id,
        references=references,
        api_key=api_key,
        ingest_id=ingest_id,
        batch_name=batch_name,
        notifications_url=notifications_url,
        notification_categories=notification_categories,
    )
    print(f"Ingest triggered. Ingest ID: {response.ingest_id}")

    if notifications_url:
        print(f"Monitor updates that will be sent to: {notifications_url}")
        print(
            f"You can also use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` command "
            f"to check progress."
        )
    else:
        print(
            f"Use `inference rf-cloud data-staging list-ingest-details --batch-id {batch_id}` "
            "command to watch the ingest progress. If you want automated updates - use `--notifications-url` option "
            "of this command."
        )

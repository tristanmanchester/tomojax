"""Client wire types for requests and replies served by the native worker."""

from __future__ import annotations

from typing import Annotated, Literal

import msgspec

from tomojax.cli.operations import Inspect, Open, Plan, Run
from tomojax.wire.arrays import Array, Count, Id, Positive, Record
from tomojax.wire.progress import JsonObject

type Digest = Annotated[str, msgspec.Meta(pattern="^[0-9a-fA-F]{64}$")]
type TransferSize = Annotated[int, msgspec.Meta(ge=0, le=100 << 20)]
type Launcher = Literal["inline", "process", "slurm"]


class ListFiles(Record, tag="list"):
    path: str | None = None
    after: str | None = None
    limit: Annotated[int, msgspec.Meta(ge=1, le=4096)] = 4096


class FileEntry(Record):
    name: str
    kind: Literal["directory", "file", "symlink", "other"]
    size: Count
    modified: float
    hdf5: bool


class Listing(Record, tag="list"):
    directory: bool
    path: str
    writable: bool
    entries: tuple[FileEntry, ...]
    after: str | None


class ProjectFolder(Record):
    type: Literal["project_results"]
    project: Id


class ClaimFolder(ProjectFolder, tag="claim", tag_field="action"):
    parent: str
    name: Id
    exact: bool = False


class VerifyFolder(ProjectFolder, tag="verify", tag_field="action"):
    path: str


class DeleteResult(ProjectFolder, tag="delete", tag_field="action"):
    path: str


class ProjectPath(Record, tag="project_results"):
    path: str


class Stored(Record, tag="stored"):
    path: str
    inspection: JsonObject | None = None


class StackSettings(Record):
    sample: bool = False
    volume: bool = False
    angles: str | None = None
    flats: str | None = None
    darks: str | None = None
    reverse: bool = False
    pitch: float | None = None
    unit: str = ""


class ReadImageStack(Record, tag="read_image_stack"):
    path: str
    cache: str
    settings: StackSettings


class StoredArray(Array):
    """Image stacks may have an unspecified value unit."""

    unit: str


class StoredResult(Record, tag="stored"):
    kind: str | None
    arrays: dict[str, StoredArray]
    report: JsonObject | None


class Peek(Record, tag="peek"):
    path: str


class DatasetHeader(Record):
    shape: tuple[Count, ...]
    dtype: str


class PeekFile(Record, tag="peek"):
    datasets: dict[str, DatasetHeader]
    unreadable: dict[str, str]


class PeekDirectory(Record, tag="peek"):
    record: bool
    directory: str
    datasets: dict[str, str]
    candidate_count: Count
    subdirectories: tuple[str, ...]
    subdirectory_count: Count
    tiff_files: Count
    checkpoints: tuple[str, ...]
    omitted: Count


class CopySource(Record):
    path: str
    name: str
    artifact: Id | None = None


class CopyFiles(Record, tag="copy"):
    sources: tuple[CopySource, ...]
    destination: str
    documents: JsonObject = msgspec.field(default_factory=dict)


class CopyResult(Record, tag="copy"):
    path: str
    bytes: Count


class Upload(Record, tag="upload"):
    path: str
    bytes: TransferSize
    sha256: Digest
    notify_ready: bool = False


class UploadReady(Record, tag="progress"):
    request: Id
    stage: Literal["upload_ready"]


class Download(Record, tag="download"):
    path: str
    artifact: Id | None = None


class DownloadResult(Record, tag="download"):
    bytes: TransferSize
    sha256: Digest


class SessionStartup(Record, tag="session_startup"):
    enabled: bool


class SiteResources(Record, tag="site_resources"):
    pass


class Resources(Record):
    partition: str | None = None
    gpus: Count | None = None
    gpu_type: str | None = None
    cores: Count | None = None
    memory_mib: Count | None = None
    time_minutes: Count | None = None
    device: str | None = None
    additional: tuple[str, ...] = ()


class SetSessionResources(Record, tag="set_session_resources"):
    resources: Resources


class SessionAllocation(Record, tag="session_allocation"):
    resources: Resources
    session: tuple[str, ...]


class SiteInventory(Record):
    checked_at: Count
    partitions: tuple[JsonObject, ...] | None
    devices: tuple[str, ...]


class SiteResourcesResult(Record, tag="site_resources"):
    site: SiteInventory
    defaults: tuple[str, ...]
    job_defaults: JsonObject
    session: tuple[str, ...]
    session_resources: JsonObject | None


class ScriptLine(Record):
    id: Id
    command: Run | Open | Inspect | Plan
    publish: bool = False
    channel: Id | None = None


class StageArrayTask(Record, tag="stage_array_task"):
    directory: str
    script: Annotated[tuple[ScriptLine, ...], msgspec.Meta(min_length=1)]
    series: str | None = None


class Submit(StageArrayTask, tag="submit"):
    options: str = ""
    resources: Resources | None = None
    session: bool = False


class SubmitArray(Record, tag="submit_array"):
    directories: tuple[str, ...]
    concurrency: Positive
    resources: Resources | None = None


class SeriesControl(Record, tag="series_control"):
    jobs: str
    series: str
    paused: bool


class Jobs(Record, tag="jobs"):
    root: str


class Job(Record, tag="job"):
    directory: str
    offset: Count = 0
    limit: Count = 65536


class JobControl(Record, tag="job_control"):
    directory: str
    action: Literal["cancel", "pause", "resume", "abandon"]


class JobDirectory(Record):
    directory: str


class JobState(JobDirectory):
    state: Literal[
        "not_launched",
        "queued",
        "running",
        "unknown",
        "completed",
        "failed",
        "canceled",
        "interrupted",
    ]
    cancel_requested: bool
    pause_requested: bool
    abandoned: bool
    receipt: JsonObject | None
    checkpoint: JsonObject | None
    resources: Resources | None
    launcher: Launcher | None
    job_name: str | None
    detail: str


class JobResult(JobState, tag="job"):
    records: tuple[JsonObject, ...] | msgspec.UnsetType = msgspec.UNSET
    offset: Count | msgspec.UnsetType = msgspec.UNSET
    preview: JsonObject | None | msgspec.UnsetType = msgspec.UNSET


class JobsResult(Record, tag="jobs"):
    jobs: tuple[JobState, ...]


class StagedJobs(Record, tag="jobs"):
    jobs: tuple[JobDirectory, ...]


COMMANDS = (
    ListFiles,
    ClaimFolder,
    VerifyFolder,
    DeleteResult,
    Stored,
    ReadImageStack,
    Peek,
    CopyFiles,
    Upload,
    Download,
    SessionStartup,
    SiteResources,
    SetSessionResources,
    Submit,
    StageArrayTask,
    SubmitArray,
    SeriesControl,
    Jobs,
    Job,
    JobControl,
)
RESULTS = (
    Listing,
    ProjectPath,
    StoredResult,
    PeekFile,
    PeekDirectory,
    CopyResult,
    DownloadResult,
    SessionAllocation,
    SiteResourcesResult,
    JobResult,
    JobsResult,
    StagedJobs,
)

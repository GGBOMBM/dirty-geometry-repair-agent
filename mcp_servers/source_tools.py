"""Proposal and isolated execution of library-backed repair tools."""

import json
import re
import shutil
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from threading import Event, Thread
from typing import Annotated, Literal
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from geometry.mesh import Mesh

MAX_SOURCE = 12_000
MAX_SOURCE_PURPOSE = 250
MAX_WIRE = 32 * 1024 * 1024
MAX_ITEMS = 500_000
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
CONTRACT = "org.mesh-repair.source-tools"


class SourceBody(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    language: Literal["python", "cpp"]
    code: Annotated[str, Field(min_length=1, max_length=MAX_SOURCE)]
    purpose: Annotated[str, Field(min_length=1, max_length=MAX_SOURCE_PURPOSE)]


class SourceProposal(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    source_tool: SourceBody


@dataclass(frozen=True)
class SourceRecipe:
    language: str
    code: str
    purpose: str
    name: str
    version: str

    @classmethod
    def parse(cls, proposal: object, image_id: str | None):
        if not image_id or not IMAGE_ID.fullmatch(image_id):
            raise ValueError("Compiled source extensions require a configured local sandbox image")
        try:
            body = SourceProposal.model_validate(proposal).source_tool
        except ValidationError as exc:
            issues = exc.errors(include_url=False, include_context=False, include_input=False)
            details = [f"{'.'.join(map(str, issue['loc']))[:80] or 'extension'}: {issue['msg']}"
                       for issue in issues[:3]]
            raise ValueError("Invalid source extension. " + ". ".join(details)) from exc
        if not body.code.strip() or "\0" in body.code:
            raise ValueError("Source extension code is empty or invalid")
        fingerprint = sha256(json.dumps([1, image_id, body.language, body.code]).encode()).hexdigest()
        return cls(body.language, body.code, body.purpose, f"ext_{fingerprint[:20]}", f"source-v1:{fingerprint}")

    def payload(self):
        return {"source_tool": {"language": self.language, "code": self.code, "purpose": self.purpose}}

    def description(self):
        return {"source_tool": {"language": self.language, "purpose": self.purpose}}


@dataclass(frozen=True)
class SourceSandbox:
    command: tuple[str, ...]
    image_id: str
    libraries: str = ""

    @staticmethod
    def docker_command() -> tuple[str, ...]:
        docker = shutil.which("docker")
        if docker is None:
            raise RuntimeError("Local Docker CLI is unavailable")
        return docker, "--context", "default"

    @classmethod
    def discover(cls, image: str):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{0,254}", image):
            raise ValueError("Invalid source tool image name")
        command = cls.docker_command()
        try:
            result = subprocess.run([*command, "image", "inspect", image], capture_output=True, timeout=8, check=True)
            info, = json.loads(result.stdout)
            config = info["Config"]
            labels = config.get("Labels") or {}
            image_id = info["Id"]
            if (info["Os"] != "linux" or config.get("Volumes") or labels.get(CONTRACT) != "1"
                    or not IMAGE_ID.fullmatch(image_id)):
                raise ValueError("Source image must be Linux, declare contract 1 and have no image volumes")
        except (OSError, subprocess.SubprocessError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError("Local Docker source image could not be inspected") from exc
        return cls(command, image_id, str(labels.get(f"{CONTRACT}.libraries", ""))[:800])

    def run(self, recipe: SourceRecipe, mesh: Mesh, timeout: float) -> Mesh:
        if not (0 < len(mesh.points) <= MAX_ITEMS and 0 < len(mesh.faces) <= MAX_ITEMS):
            raise ValueError("Mesh exceeds source extension size limits")
        request = json.dumps({
            "language": recipe.language, "code": recipe.code,
            "points": mesh.points.tolist(), "faces": mesh.faces.tolist(),
        }, separators=(",", ":"), allow_nan=False).encode()
        if len(request) > MAX_WIRE:
            raise ValueError("Mesh exceeds the source extension wire limit")
        name = f"mesh-source-{uuid4().hex}"
        command = [*self.command, "run", "--rm", "--interactive", "--pull=never", "--name", name,
                   "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                   "--user=65534:65534", "--pids-limit=64", "--cpus=2", "--memory=3g", "--memory-swap=3g",
                   "--log-driver=none", "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=256m,mode=1777",
                   "--entrypoint=/usr/bin/timeout", self.image_id, "-s", "KILL", f"{timeout:g}s",
                   "/usr/local/bin/python", "/opt/mesh-source/runner.py"]
        try:
            response = _run_bounded(command, request, timeout)
        except (OSError, RuntimeError):
            # Stop the container even if only the client process was terminated.
            with suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run([*self.command, "rm", "-f", name], capture_output=True, timeout=3)
            raise
        return _decode_mesh(response)


def _run_bounded(command: list[str], request: bytes, timeout: float) -> bytes:
    buffers = [bytearray(), bytearray()]
    overflow = Event()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        def feed():
            try:
                with proc.stdin as stream:
                    stream.write(request)
            except OSError:
                pass

        def read(stream, output, limit):
            while data := stream.read(65536):
                if len(output) + len(data) > limit:
                    overflow.set()
                    with suppress(OSError):
                        proc.kill()
                    return
                output.extend(data)

        threads = [Thread(target=feed), Thread(target=read, args=(proc.stdout, buffers[0], MAX_WIRE)),
                   Thread(target=read, args=(proc.stderr, buffers[1], 128 * 1024))]
        for thread in threads:
            thread.start()
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise RuntimeError("Source extension hit its execution deadline") from None
        finally:
            for thread in threads:
                thread.join()
    if overflow.is_set():
        raise RuntimeError("Source extension exceeded its output limit")
    if code:
        reason = buffers[1].decode(errors="replace").strip()[-1200:]
        raise RuntimeError(f"Source extension failed ({code}): {reason or 'no diagnostics'}")
    return bytes(buffers[0])


def _decode_mesh(response: bytes) -> Mesh:
    try:
        result = json.loads(response)
        if not isinstance(result, dict) or result.keys() != {"points", "faces"}:
            raise ValueError()
        points = np.asarray(result["points"])
        faces = np.asarray(result["faces"])
        if (points.ndim != 2 or points.shape[1] != 3 or not 0 < len(points) <= MAX_ITEMS
                or points.dtype.kind not in "iuf" or not np.isfinite(points).all()
                or faces.ndim != 2 or faces.shape[1] != 3 or not 0 < len(faces) <= MAX_ITEMS
                or faces.dtype.kind not in "iu" or np.any(faces < 0) or np.any(faces >= len(points))):
            raise ValueError()
        return Mesh(points.astype(np.float64), faces.astype(np.int64))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Source extension returned an invalid triangle mesh") from exc

"""Native paired-scans-v1 reader and N87 evidence preparation for A5_N88.

Uses the existing S3 storage client. Does not require invented release metadata,
contract JSON or development-roster JSON. The source release is immutable.

N87 generation is optional and requires four installed frozen runtime assets.
Evidence generation does NOT imply dataset/training authorisation.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from app.dataset_ingestion.config import settings

router = APIRouter(prefix="/api/a5-native", tags=["A5 native release"])
PREFIX = f"{settings.prefix + '/' if settings.prefix else ''}paired_scan_evidence/v1/releases/"
INTENDED_USES = {
    "model_training",
    "pprint_final_cnn",
    "pprint_calibration",
    "pprint_threshold",
    "pprint_comparison",
}
HEX = re.compile(r"^[a-f0-9]{64}$")
REQUIRED = ("clean.png", "returned_aligned.png", "authoritative_mask.png", "homography.json")
MAX_BYTES = 40_000_000
MAX_ZIP_BYTES = 200_000_000
ASSET_ENV = (
    "A5_N87_YOLO_CHECKPOINT", "A5_N87_V89_OPERATOR",
    "A5_N87_PRINT_BUNDLE", "A5_N87_REMOVE_BUNDLE",
)


class Build(BaseModel):
    lock_id: str
    pages: list[str]


N87Build = Build


def connection():
    from app.dataset_ingestion import storage as store
    return store.client(), store.settings.bucket


def read(s3, bucket, key):
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        if obj.get("ContentLength", 0) > MAX_BYTES:
            raise HTTPException(422, "S3 object too large")
        raw = obj["Body"].read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise HTTPException(422, "S3 object too large")
        return raw
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"S3 read failed for s3://{bucket}/{key}: {type(exc).__name__}: {exc}") from exc


def json_at(s3, bucket, key):
    try:
        value = json.loads(read(s3, bucket, key))
        if not isinstance(value, dict):
            raise ValueError("JSON root must be an object")
        return value
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422, f"Invalid JSON at {key}: {exc}") from exc


def release_prefix(lock):
    if not isinstance(lock, str) or not HEX.fullmatch(lock):
        raise HTTPException(422, "Invalid release lock ID")
    return PREFIX + lock + "/"


def valid_page(page):
    # Published page names may contain spaces.
    return (isinstance(page, str) and bool(page) and len(page) <= 200
            and page not in (".", "..") and "/" not in page
            and "\\" not in page and "\x00" not in page
            and not any(ord(ch) < 32 for ch in page))


def committed(s3, bucket, lock):
    doc = json_at(s3, bucket, release_prefix(lock) + "COMMIT.json")
    if (doc.get("schema") != "paired-scans-v1" or doc.get("lock_id") != lock
            or type(doc.get("pages")) is not int or doc["pages"] < 1):
        raise HTTPException(422, "Invalid paired-scans-v1 COMMIT")
    intended_use = doc.get("intended_use")
    if intended_use is not None and (
            not isinstance(intended_use, str) or intended_use not in INTENDED_USES):
        raise HTTPException(409, "Source release has an invalid intended-use designation")
    return doc


def list_pages(s3, bucket, lock):
    base = release_prefix(lock) + "pages/"
    found, token = set(), None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": base, "MaxKeys": 1000}
        if token:
            kwargs["ContinuationToken"] = token
        try:
            response = s3.list_objects_v2(**kwargs)
        except Exception as exc:
            raise HTTPException(502, f"S3 list failed: {exc}") from exc
        for obj in response.get("Contents", []):
            key = obj["Key"]
            if key.startswith(base) and key.endswith("/metadata.json"):
                page = key[len(base):-len("/metadata.json")]
                if valid_page(page):
                    found.add(page)
        if not response.get("IsTruncated"):
            break
        token = response.get("NextContinuationToken")
        if not token:
            raise HTTPException(502, "Incomplete S3 listing")
    return sorted(found)


def metadata(s3, bucket, lock, page):
    if not valid_page(page):
        raise HTTPException(422, "Invalid page name")
    m = json_at(s3, bucket, release_prefix(lock) + "pages/" + page + "/metadata.json")
    if m.get("page") != page or not isinstance(m.get("files"), dict):
        raise HTTPException(422, f"{page}: invalid page metadata")
    release_use = committed(s3, bucket, lock).get("intended_use")
    if release_use is not None and m.get("intended_use") != release_use:
        raise HTTPException(409, f"{page}: intended-use metadata does not match the release")
    return m


def require_intended_use(metadata, allowed):
    intended_use = metadata.get("intended_use")
    if not isinstance(intended_use, str) or intended_use not in allowed:
        raise HTTPException(
            409,
            f"Source intended use {intended_use or 'unspecified'} is not allowed here",
        )
    return intended_use


def page_gate(m):
    warnings = []
    if m.get("review", {}).get("approved") is not True:
        warnings.append("not human approved")
    if m.get("review", {}).get("mask_sha256") != m.get("files", {}).get("authoritative_mask.png"):
        warnings.append("review mask hash differs from file hash")
    if m.get("registration", {}).get("automatic_gate") != "PASS":
        warnings.append("registration gate is not PASS; recorded evidence must be audited")
    if m.get("training_eligibility") != "ELIGIBLE":
        warnings.append("training eligibility awaits dataset-builder audit")
    return warnings


def image(data, name):
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 2 or a.dtype != np.uint8:
        raise HTTPException(422, f"{name}: expected grayscale 8-bit image")
    return a


def verified_files(s3, bucket, lock, page, m, *, filenames=REQUIRED):
    base = release_prefix(lock) + "pages/" + page + "/"
    files, arrays = {}, {}
    for filename in filenames:
        if filename not in REQUIRED:
            raise HTTPException(422, f"{page}: unsupported evidence file")
        expected = m["files"].get(filename)
        if not isinstance(expected, str) or not HEX.fullmatch(expected):
            raise HTTPException(422, f"{page}: missing SHA-256 for {filename}")
        raw = read(s3, bucket, base + filename)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise HTTPException(409, f"{page}: SHA-256 mismatch for {filename}")
        files[filename] = raw
        if filename.endswith(".png"):
            arrays[filename] = image(raw, filename)
        else:
            try:
                value = json.loads(raw)
                if not isinstance(value, (dict, list)):
                    raise ValueError("not a homography JSON object/array")
            except (ValueError, UnicodeError) as exc:
                raise HTTPException(422, f"{page}: invalid homography JSON") from exc
    if len({a.shape for a in arrays.values()}) != 1:
        raise HTTPException(409, f"{page}: image shape mismatch")
    if ("authoritative_mask.png" in arrays
            and not np.isin(arrays["authoritative_mask.png"], [0, 255]).all()):
        raise HTTPException(409, f"{page}: nonbinary authoritative mask")
    return files


def selected(req):
    s3, bucket = connection()
    commit = committed(s3, bucket, req.lock_id)
    available = list_pages(s3, bucket, req.lock_id)
    if len(available) != commit["pages"]:
        raise HTTPException(409, "COMMIT page count differs from available page metadata")
    if (not req.pages or len(req.pages) != len(set(req.pages))
            or not set(req.pages).issubset(available)):
        raise HTTPException(422, "Invalid page selection")
    return s3, bucket, commit


def approved(m, page):
    if m.get("review", {}).get("approved") is not True:
        raise HTTPException(409, f"{page}: authoritative mask is not approved")
    if m.get("review", {}).get("mask_sha256") != m["files"].get("authoritative_mask.png"):
        raise HTTPException(409, f"{page}: reviewed mask SHA-256 mismatch")
    if not m.get("source_group"):
        raise HTTPException(422, f"{page}: missing source group")


def make_zip(entries, filename):
    if sum(len(raw) for _, raw in entries) > MAX_ZIP_BYTES:
        raise HTTPException(422, "Selected evidence exceeds ZIP size limit")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, raw in entries:
            z.writestr(path, raw)
    return Response(out.getvalue(), media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "no-store",
    })


def n87_completed_sources(s3, bucket):
      """Return source release IDs only for verified committed N87 evidence.

      Fail closed on storage/listing errors: never offer potentially completed
      releases for another run when completion cannot be established.
      """
      prefix = "music_annotation_evidence/a5_n87/releases/"
      identities = set()
      token = None
      while True:
          kw = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": 1000}
          if token:
              kw["ContinuationToken"] = token
          try:
              result = s3.list_objects_v2(**kw)
          except Exception as exc:
              raise HTTPException(502, f"N87 evidence listing failed: {exc}") from exc
          for obj in result.get("Contents", []):
              key = obj["Key"]
              if not key.endswith("/COMMIT.json"):
                  continue
              release_id = key[len(prefix):-len("/COMMIT.json")]
              if not HEX.fullmatch(release_id):
                  continue
              base = prefix + release_id + "/"
              commit = json_at(s3, bucket, base + "COMMIT.json")
              if commit.get("schema") != "a5-build-only-v1" or not isinstance(commit.get("files"), dict):
                  continue
              inventory = commit["files"]
              if not inventory or "source_identity.json" not in inventory or "manifest.json" not in inventory:
                  continue
              source_bytes = read(s3, bucket, base + "source_identity.json")
              manifest_bytes = read(s3, bucket, base + "manifest.json")
              if (hashlib.sha256(source_bytes).hexdigest() != inventory["source_identity.json"]
                      or hashlib.sha256(manifest_bytes).hexdigest() != inventory["manifest.json"]):
                  raise HTTPException(409, "N87 committed evidence hash mismatch")
              identity = json.loads(source_bytes)
              manifest = json.loads(manifest_bytes)
              source = identity.get("source_lock")
              if (HEX.fullmatch(source or "") and identity.get("post_lock_truth") is False
                      and manifest.get("schema") == "a5-n87-a1-evidence-v3"
                      and manifest.get("model_training") is False):
                  identities.add(source)
          if not result.get("IsTruncated"):
              break
          token = result.get("NextContinuationToken")
          if not token:
              raise HTTPException(502, "Incomplete N87 evidence listing")
      return identities

@router.get("/releases")
def releases():
    s3, bucket = connection()
    found, token = set(), None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": PREFIX, "MaxKeys": 1000}
        if token:
            kwargs["ContinuationToken"] = token
        try:
            response = s3.list_objects_v2(**kwargs)
        except Exception as exc:
            raise HTTPException(502, f"S3 list failed: {exc}") from exc
        for obj in response.get("Contents", []):
            suffix = obj["Key"][len(PREFIX):]
            if suffix.endswith("/COMMIT.json"):
                lock = suffix[:-len("/COMMIT.json")]
                if HEX.fullmatch(lock):
                    found.add(lock)
        if not response.get("IsTruncated"):
            break
        token = response.get("NextContinuationToken")
        if not token:
            raise HTTPException(502, "Incomplete S3 listing")
    completed = n87_completed_sources(s3, bucket)
    return {"releases": [{"lock_id": lock} for lock in sorted(found - completed)]}



def registration_approval_label(m):
    """Only explicit accepted provenance determines the displayed method."""
    review = m.get("registration_review") or {}
    if not isinstance(review, dict) or review.get("accepted") is not True:
        return "Approval method not recorded"
    if review.get("automatic") is True:
        return "Automatic alignment approved"
    if review.get("automatic") is False:
        return "Manual alignment approved"
    return "Alignment approved (method unverified)"


def provenance_key(lock):
    return release_prefix(lock) + "provenance/registration-v1.json"


def provenance(s3, bucket, lock):
    key = provenance_key(lock)
    try:
        doc = json_at(s3, bucket, key)
    except HTTPException as exc:
        # A missing supplement is normal for older published releases.
        if exc.status_code == 502 and any(x in str(exc.detail) for x in ("NoSuchKey", "404", "NotFound")):
            return None
        raise
    if doc.get("schema") != "paired-registration-provenance-v1" or doc.get("lock_id") != lock:
        raise HTTPException(409, "Invalid registration provenance supplement")
    return doc


class ReconcileRegistration(BaseModel):
    lock_id: str
    batch_id: str


@router.post("/reconcile-registration")
def reconcile_registration(request: ReconcileRegistration):
    """Write-once supplementary provenance; never modify committed release evidence."""
    import botocore.exceptions
    s3, bucket = connection()
    lock = request.lock_id
    commit = committed(s3, bucket, lock)
    if not re.fullmatch(r"[a-f0-9]{32}", request.batch_id):
        raise HTTPException(422, "Invalid source batch ID")
    source_key = ("paired_scan_evidence/v1/batches/"
                  + request.batch_id + "/manifest.json")
    source = json_at(s3, bucket, source_key)
    if source.get("lock_id") != lock or source.get("state") != "PUBLISHED":
        raise HTTPException(409, "Source batch is not the published release")
    source_pages = source.get("pages") or {}
    published_pages = list_pages(s3, bucket, lock)
    if len(published_pages) != commit["pages"] or set(published_pages) != set(source_pages):
        raise HTTPException(409, "Published pages do not match source batch")
    verified = {}
    for page in published_pages:
        m = metadata(s3, bucket, lock, page)
        original = source_pages[page]
        review = original.get("registration_review") or {}
        if review.get("accepted") is not True or type(review.get("automatic")) is not bool:
            raise HTTPException(409, f"{page}: accepted registration provenance missing")
        if original.get("review", {}).get("approved") is not True:
            raise HTTPException(409, f"{page}: source mask not approved")
        if m.get("review", {}).get("mask_sha256") != original.get("review", {}).get("mask_sha256"):
            raise HTTPException(409, f"{page}: mask approval mismatch")
        for name, field in (("returned_aligned.png", "aligned_sha256"), ("homography.json", "homography_sha256")):
            expected = review.get(field)
            if not isinstance(expected, str) or not HEX.fullmatch(expected):
                raise HTTPException(409, f"{page}: invalid accepted {field}")
            key = release_prefix(lock) + "pages/" + page + "/" + name
            if hashlib.sha256(read(s3, bucket, key)).hexdigest() != expected or m["files"].get(name) != expected:
                raise HTTPException(409, f"{page}: published alignment hash mismatch")
        if m.get("pair_id") != hashlib.sha256(json.dumps({"page":page,"files":m["files"]},sort_keys=True,separators=(",",":")).encode()).hexdigest():
            raise HTTPException(409, f"{page}: pair identity mismatch")
        verified[page] = {"pair_id": m["pair_id"], "registration_review": review,
                          "aligned_sha256": review["aligned_sha256"],
                          "homography_sha256": review["homography_sha256"]}
    doc = {"schema":"paired-registration-provenance-v1", "lock_id":lock,
           "source_batch_id":request.batch_id,"pages":verified}
    data = json.dumps(doc,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
    key = provenance_key(lock)
    try:
        existing = read(s3,bucket,key)
    except HTTPException as exc:
        if exc.status_code != 502 or not any(x in str(exc.detail) for x in ("NoSuchKey", "404", "NotFound")):
            raise
    else:
        if existing != data:
            raise HTTPException(409, "Existing provenance supplement differs")
        return {"status":"already_verified", "pages":len(verified)}
    try:
        s3.put_object(Bucket=bucket,Key=key,Body=data,ContentType="application/json",IfNoneMatch="*")
    except botocore.exceptions.ClientError as exc:
        raise HTTPException(409, f"Provenance write conflict: {exc.response['Error']['Code']}") from exc
    return {"status":"created", "pages":len(verified)}


@router.get("/inspect")
def inspect(lock_id: str):
    s3, bucket = connection()
    commit = committed(s3, bucket, lock_id)
    pages = list_pages(s3, bucket, lock_id)
    if len(pages) != commit["pages"]:
        raise HTTPException(409, "COMMIT page count mismatch")
    supplement = provenance(s3, bucket, lock_id)
    records = []
    for page in pages:
        m = metadata(s3, bucket, lock_id, page)
        accepted = m
        if supplement:
            evidence = (supplement.get("pages") or {}).get(page) or {}
            review = evidence.get("registration_review") or {}
            if (evidence.get("pair_id") != m.get("pair_id") or
                evidence.get("aligned_sha256") != m.get("files", {}).get("returned_aligned.png") or
                evidence.get("homography_sha256") != m.get("files", {}).get("homography.json") or
                review.get("aligned_sha256") != evidence.get("aligned_sha256") or
                review.get("homography_sha256") != evidence.get("homography_sha256")):
                raise HTTPException(409, f"{page}: provenance supplement mismatch")
            accepted = dict(m, registration_review=review)
        records.append({"page": page, "edition": m.get("edition"),
                        "source_group": m.get("source_group"),
                        "approved": m.get("review", {}).get("approved"),
                        "registration_gate": m.get("registration", {}).get("automatic_gate"),
                        "registration_approval": registration_approval_label(accepted),
                        "eligibility": m.get("training_eligibility"),
                        "warnings": page_gate(m)})
    return {"lock_id": lock_id, "commit": commit, "pages": records,
            "status": "PAIRED_EVIDENCE_NOT_A5_TRAIN_READY"}


@router.post("/prepare")
def prepare(req: Build):
    s3, bucket, commit = selected(req)
    entries, records = [], []
    for page in sorted(req.pages):
        m = metadata(s3, bucket, req.lock_id, page)
        approved(m, page)
        files = verified_files(s3, bucket, req.lock_id, page, m)
        entries.extend((f"pages/{page}/{name}", raw) for name, raw in files.items())
        entries.append((f"pages/{page}/metadata.json", json.dumps(m, indent=2).encode()))
        records.append({"page": page, "source_group": m["source_group"],
                        "edition": m.get("edition"), "review_approved": True,
                        "registration_gate": m.get("registration", {}).get("automatic_gate"),
                        "training_eligibility": m.get("training_eligibility"),
                        "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                        "status": "VERIFIED_PAIRED_EVIDENCE"})
    manifest = {"schema": "a5-n88-native-ingestor-preparation-v2",
                "lock_id": req.lock_id, "source_commit": commit, "pages": records,
                "status": "VERIFIED_PAIRED_EVIDENCE_NOT_A5_TRAIN_READY",
                "a1_route_status": "NOT_GENERATED", "yolo_probability_status": "NOT_GENERATED",
                "n87_label_status": "NOT_GENERATED", "training_authorised": False,
                "source_role": "paired_scan_evidence", "no_s3_writes": True}
    entries.extend([
        ("preparation_manifest.json", json.dumps(manifest, indent=2).encode()),
        ("COMMIT.json", json.dumps(commit, indent=2).encode()),
        ("README.txt", b"Verified paired-scan evidence. N87/N88 dataset audit required before training.\n"),
    ])
    return make_zip(entries, "a5_verified_ingestor_evidence.zip")


@router.get("/n87-config")
def n87_config():
    configured = {name: bool(os.getenv(name) and Path(os.getenv(name)).exists())
                  for name in ASSET_ENV}
    return {"configured": configured, "ready": all(configured.values()),
            "status": "N87_GENERATOR_ONLY_NOT_TRAINING_READY",
            "note": "No N87 contract or development roster environment variables are required."}


@router.post("/prepare-n87")
def prepare_n87(req: N87Build):
    """Generate provisional N87 evidence from reviewed, hash-verified S3 pages.

    Does not demand a training-eligibility flag before dataset preparation.
    Model/operator paths still need to be installed on the HF server.
    """
    from .a5_n87_replacement import generate, sha256_file

    env = {name: os.getenv(name, "") for name in ASSET_ENV}
    missing = [name for name, path in env.items() if not path or not Path(path).exists()]
    if missing:
        raise HTTPException(503, "N87 frozen runtime assets unavailable: " + ", ".join(missing))
    s3, bucket, commit = selected(req)
    with tempfile.TemporaryDirectory(prefix="a5_n87_") as tmp:
        root = Path(tmp)
        roster = []
        for page_index, page in enumerate(sorted(req.pages)):
            m = metadata(s3, bucket, req.lock_id, page)
            approved(m, page)
            files = verified_files(s3, bucket, req.lock_id, page, m)
            # Ingestor registration REVIEW is retained, not misrepresented as PASS.
            # The page may be prepared for a later audit without pre-authorisation.
            observed = root / f"page-{page_index:04d}-observed.png"
            reviewed = root / f"page-{page_index:04d}-reviewed.png"
            observed.write_bytes(files["returned_aligned.png"])
            reviewed.write_bytes(files["authoritative_mask.png"])
            roster.append({"page": page, "observed": str(observed),
                           "reviewed_mask": str(reviewed),
                           "reviewed_mask_sha256": m["files"]["authoritative_mask.png"],
                           "source_group": m["source_group"],
                           # Generator's role token is an API requirement, not
                           # an assertion of training split or authorisation.
                           "role": "PAIRED_HITL_DEVELOPMENT",
                           "review_approved": True})
        roster_path = root / "verified_roster.json"
        roster_path.write_text(json.dumps(roster, indent=2))
        # These hashes record what was used, not proof of independently frozen identity.
        contract = {"yolo_checkpoint_sha256": sha256_file(env["A5_N87_YOLO_CHECKPOINT"]),
                    "v89_operator_sha256": sha256_file(env["A5_N87_V89_OPERATOR"])}
        contract_path = root / "observed_asset_hashes.json"
        contract_path.write_text(json.dumps(contract, indent=2))
        output = root / "generated"
        try:
            result = generate(roster_path, env["A5_N87_YOLO_CHECKPOINT"],
                              env["A5_N87_V89_OPERATOR"], env["A5_N87_PRINT_BUNDLE"],
                              env["A5_N87_REMOVE_BUNDLE"], contract_path, output,
                              device=os.getenv("A5_N87_DEVICE", "cpu"))
        except Exception as exc:
            raise HTTPException(422, f"N87 generator failed: {type(exc).__name__}: {exc}") from exc
        if result.get("dataset_release") is not False or result.get("model_training") is not False:
            raise HTTPException(500, "N87 generator violated non-release contract")
        entries = [("n87_evidence/" + p.relative_to(output).as_posix(), p.read_bytes())
                   for p in sorted(output.rglob("*")) if p.is_file()]
        identity = {"lock_id": req.lock_id, "source_commit": commit,
                    "model_and_operator_hashes_observed": contract,
                    "frozen_identity_independently_verified": False,
                    "registration_review_required_before_training": True,
                    "source_group_split_audit_required": True,
                    "status": "N87_GENERATOR_EVIDENCE_ONLY_NOT_TRAINING_READY",
                    "training_authorised": False}
        entries.append(("source_identity.json", json.dumps(identity, indent=2).encode()))
        return make_zip(entries, "a5_n87_generated_evidence.zip")

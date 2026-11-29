from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import csv
import hashlib
import io
import json
import shutil
import stat
import zipfile

import cv2
import numpy as np

from .final_evidence_upload import (
    EVIDENCE_SCHEMA_VERSION, commit_staged_object, file_record,
    get_s3_client, training_sample_id, write_json,
)
from .a5_n88_operator import A5N88Config, run_a5_n88


SUPPORTED = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
}

MAX_UPLOAD_BYTES = 1_000_000_000
MAX_FILES = 5000
MAX_UNCOMPRESSED_BYTES = 4_000_000_000
HISTORICAL_DATA_ROLE = "TRAINING_ELIGIBLE"
HISTORICAL_INGESTION_METHOD = "HISTORICAL_YOLO_CORPUS_IMPORT"


class BatchFailure(RuntimeError):
    pass


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def _array_sha256(value) -> str:
    array = np.ascontiguousarray(
        np.asarray(value)
    )

    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())

    return digest.hexdigest()


def _safe_members(
    archive: zipfile.ZipFile,
):
    members = archive.infolist()

    if len(members) > MAX_FILES:
        raise BatchFailure(
            "ZIP contains too many entries: "
            f"{len(members)}"
        )

    total_uncompressed = sum(
        int(item.file_size)
        for item in members
    )

    if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
        raise BatchFailure(
            "ZIP uncompressed size exceeds the batch limit"
        )

    seen_paths: set[str] = set()

    for item in members:
        raw_name = item.filename

        if not raw_name:
            raise BatchFailure(
                "ZIP contains an unnamed entry"
            )

        if "\x00" in raw_name:
            raise BatchFailure(
                "ZIP member contains a null character"
            )

        if "\\" in raw_name:
            raise BatchFailure(
                "ZIP member uses backslashes: "
                f"{raw_name}"
            )

        path = PurePosixPath(raw_name)

        if (
            path.is_absolute()
            or ".." in path.parts
            or not path.parts
        ):
            raise BatchFailure(
                "Unsafe ZIP member path: "
                f"{raw_name}"
            )

        first_part = path.parts[0]

        if (
            len(first_part) >= 2
            and first_part[1] == ":"
        ):
            raise BatchFailure(
                "Windows drive-style ZIP member path "
                f"is prohibited: {raw_name}"
            )

        normalised_path = str(path)

        if normalised_path in seen_paths:
            raise BatchFailure(
                "Duplicate ZIP member path: "
                f"{normalised_path}"
            )

        seen_paths.add(normalised_path)

        unix_mode = item.external_attr >> 16

        if stat.S_ISLNK(unix_mode):
            raise BatchFailure(
                "ZIP symbolic link is prohibited: "
                f"{raw_name}"
            )

        if item.flag_bits & 0x1:
            raise BatchFailure(
                "Encrypted ZIP member is prohibited: "
                f"{raw_name}"
            )

        if item.file_size < 0:
            raise BatchFailure(
                "ZIP member has an invalid size: "
                f"{raw_name}"
            )

        if item.is_dir():
            continue

        yield item


def _role(
    path: PurePosixPath,
) -> str | None:
    parts = [
        part.lower()
        for part in path.parts
    ]

    stem = path.stem.lower()

    if path.suffix.lower() not in SUPPORTED:
        return None

    mask_directories = {
        "masks",
        "mask",
        "reviewed_masks",
        "corrected_masks",
        "authoritative_masks",
    }

    mask_suffixes = (
        "_reviewed_authoritative_seed_mask",
        "_authoritative_mask",
        "_reviewed_mask",
        "_corrected_mask",
        "_mask",
    )

    if any(
        part in mask_directories
        for part in parts[:-1]
    ):
        return "mask"

    if stem.endswith(mask_suffixes):
        return "mask"

    return "observed"


def _pair_key(
    path: PurePosixPath,
    role: str,
) -> str:
    stem = path.stem

    if role == "mask":
        for suffix in (
            "_reviewed_authoritative_seed_mask",
            "_authoritative_mask",
            "_reviewed_mask",
            "_corrected_mask",
            "_mask",
        ):
            if stem.lower().endswith(suffix):
                stem = stem[:-len(suffix)]
                break

    stem = stem.strip()

    if not stem:
        raise BatchFailure(
            "Could not derive a page key from "
            f"{path}"
        )

    if stem in {".", ".."}:
        raise BatchFailure(
            "Unsafe page key derived from "
            f"{path}"
        )

    if any(
        character in stem
        for character in (
            "/",
            "\\",
            "\x00",
        )
    ):
        raise BatchFailure(
            "Unsafe page key derived from "
            f"{path}"
        )

    return stem


def _decode_gray(
    data: bytes,
    name: str,
) -> np.ndarray:
    image = cv2.imdecode(
        np.frombuffer(
            data,
            np.uint8,
        ),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise BatchFailure(
            f"Unreadable image: {name}"
        )

    if image.ndim != 2:
        raise BatchFailure(
            f"Image is not greyscale-compatible: {name}"
        )

    return np.ascontiguousarray(
        image.astype(np.uint8)
    )


def _write_png(
    path: Path,
    array,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    value = np.asarray(array)

    if value.ndim != 2:
        raise BatchFailure(
            "Could not write non-two-dimensional PNG array: "
            f"{path.name}, shape={value.shape}"
        )

    if value.dtype == bool:
        value = (
            value.astype(np.uint8)
            * 255
        )

    elif value.dtype != np.uint8:
        if not np.issubdtype(
            value.dtype,
            np.number,
        ):
            raise BatchFailure(
                "Could not write non-numeric PNG array: "
                f"{path.name}"
            )

        if not np.isfinite(value).all():
            raise BatchFailure(
                "Could not write non-finite PNG array: "
                f"{path.name}"
            )

        value = np.clip(
            value,
            0,
            255,
        ).astype(np.uint8)

    value = np.ascontiguousarray(value)

    if not cv2.imwrite(
        str(path),
        value,
    ):
        raise BatchFailure(
            f"Could not write PNG: {path.name}"
        )


def _json_safe(value):
    if isinstance(
        value,
        (
            np.integer,
            np.floating,
        ),
    ):
        return value.item()

    if isinstance(
        value,
        np.bool_,
    ):
        return bool(value)

    if isinstance(
        value,
        Path,
    ):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serialisable"
    )


def _require_result_fields(
    result: dict,
    required: set[str],
    page: str,
) -> None:
    if not isinstance(result, dict):
        raise BatchFailure(
            f"{page}: operator result is not a dictionary"
        )

    missing = sorted(
        required - set(result)
    )

    if missing:
        raise BatchFailure(
            f"{page}: operator result omitted required "
            f"fields: {missing}"
        )


def _require_shape(
    value,
    name: str,
    shape: tuple[int, int],
    page: str,
) -> np.ndarray:
    array = np.asarray(value)

    if array.shape != shape:
        raise BatchFailure(
            f"{page}: {name} shape mismatch: "
            f"expected {shape}, found {array.shape}"
        )

    return array


def _require_uint8_page(
    value,
    name: str,
    shape: tuple[int, int],
    page: str,
) -> np.ndarray:
    array = _require_shape(
        value,
        name,
        shape,
        page,
    )

    if not np.issubdtype(
        array.dtype,
        np.number,
    ):
        raise BatchFailure(
            f"{page}: {name} is not numeric"
        )

    if not np.isfinite(array).all():
        raise BatchFailure(
            f"{page}: {name} contains non-finite values"
        )

    if array.size and (
        array.min() < 0
        or array.max() > 255
    ):
        raise BatchFailure(
            f"{page}: {name} contains values outside 0..255"
        )

    return np.ascontiguousarray(
        array.astype(np.uint8)
    )


def _require_bool_page(
    value,
    name: str,
    shape: tuple[int, int],
    page: str,
) -> np.ndarray:
    array = _require_shape(
        value,
        name,
        shape,
        page,
    )

    if (
        np.issubdtype(
            array.dtype,
            np.number,
        )
        and not np.isfinite(array).all()
    ):
        raise BatchFailure(
            f"{page}: {name} contains non-finite values"
        )

    return np.ascontiguousarray(
        array.astype(bool)
    )


def _normalise_seed(
    seed: np.ndarray,
) -> np.ndarray:
    return np.ascontiguousarray(
        np.where(
            np.asarray(seed) > 0,
            255,
            0,
        ).astype(np.uint8)
    )


def _normalise_decision_map(
    value,
    name: str,
    shape: tuple[int, int],
    page: str,
) -> np.ndarray:
    array = _require_shape(
        value,
        name,
        shape,
        page,
    )

    if np.issubdtype(
        array.dtype,
        np.number,
    ):
        if not np.isfinite(array).all():
            raise BatchFailure(
                f"{page}: {name} contains non-finite values"
            )

        mapping = {
            0: "ANNOTATION",
            1: "PRINT",
            2: "UNCERTAIN",
        }

        integer = array.astype(np.int64)

        unknown = sorted(
            set(integer.ravel().tolist())
            - set(mapping)
        )

        if unknown:
            raise BatchFailure(
                f"{page}: {name} contains unknown "
                f"numeric classes: {unknown}"
            )

        result = np.asarray(
            [
                mapping[int(item)]
                for item in integer.ravel()
            ],
            dtype=object,
        ).reshape(shape)

    else:
        result = np.char.upper(
            array.astype(str)
        ).astype(object)

    allowed = {
        "PRINT",
        "ANNOTATION",
        "UNCERTAIN",
        "INELIGIBLE",
    }

    unexpected = sorted(
        set(result.ravel().tolist())
        - allowed
    )

    if unexpected:
        raise BatchFailure(
            f"{page}: {name} contains unexpected "
            f"classes: {unexpected}"
        )

    return result


def _decision_visual(
    provisional: np.ndarray,
    final: np.ndarray,
    eligible: np.ndarray,
) -> np.ndarray:
    visual = np.zeros(
        eligible.shape,
        dtype=np.uint8,
    )

    visual[
        eligible
        & (
            final == "ANNOTATION"
        )
    ] = 85

    visual[
        eligible
        & (
            final == "UNCERTAIN"
        )
    ] = 170

    visual[
        eligible
        & (
            final == "PRINT"
        )
    ] = 255

    demoted = (
        eligible
        & (
            provisional == "PRINT"
        )
        & (
            final != "PRINT"
        )
    )

    visual[demoted] = 210

    return visual


def _write_audit_json(
    path: Path,
    value: dict,
) -> None:
    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            default=_json_safe,
        ),
        encoding="utf-8",
    )



def _commit_historical_detector_pair(*, run, page, observed, seed,
                                     observed_record, mask_record):
    """Store a canonical historic YOLO training pair, content-addressably."""
    get_s3_client()
    root = Path(run) / "_detector_training_staging" / page
    if root.exists():
        shutil.rmtree(root)
    target = root / "detector_training"
    target.mkdir(parents=True, exist_ok=False)
    annotated = target / "annotated.png"
    mask = target / "authoritative_mask.png"
    _write_png(annotated, observed)
    _write_png(mask, seed)
    sample_id = training_sample_id(annotated, mask)
    metadata = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "evidence_role": "DETECTOR_TRAINING_CANDIDATE",
        "data_role": HISTORICAL_DATA_ROLE,
        "ingestion_method": HISTORICAL_INGESTION_METHOD,
        "sample_id": sample_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_page_key": page,
        "source_observed_member": observed_record["path"],
        "source_mask_member": mask_record["path"],
        "source_observed_sha256": observed_record["sha256"],
        "source_mask_sha256": mask_record["sha256"],
        "annotated_image": file_record(annotated),
        "authoritative_mask": {**file_record(mask),
            "semantics": "HUMAN_REVIEWED_UNDILATED_ANNOTATION_SEED_MASK",
            "dilation": 0},
        "previously_used_for_yolo_training": True,
        "incumbent_training_exposure": "KNOWN_EXPOSED",
        "raw_yolo_prediction_is_truth": False,
        "training_eligibility": {"detector_training": True,
            "a5_pixel_training": False, "independent_holdout": False,
            "regression_only": False},
    }
    write_json(target / "metadata.json", metadata)
    try:
        receipt = commit_staged_object(staged_directory=target,
            final_prefix="detector_training", object_id=sample_id)
        return {"stored": True, "sample_id": sample_id,
                "data_role": HISTORICAL_DATA_ROLE, **receipt}
    finally:
        shutil.rmtree(root, ignore_errors=True)

def run_batch(
    upload: bytes,
    a1_operator,
    a5_n88_config: A5N88Config,
    output_root: Path,
) -> Path:
    """Run frozen V8.9 -> Notebook 87 A1 -> A5-N88 for paired ZIP pages."""
    if not upload:
        raise BatchFailure("Uploaded ZIP is empty")
    if len(upload) > MAX_UPLOAD_BYTES:
        raise BatchFailure("Uploaded ZIP exceeds the batch limit")
    if a1_operator is None or not callable(getattr(a1_operator, "run", None)):
        raise BatchFailure("A1 operator does not provide run()")
    if not isinstance(a5_n88_config, A5N88Config):
        raise BatchFailure("a5_n88_config must be an A5N88Config")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    get_s3_client()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + "_hf045_a5_n88"
    run = output_root / run_id
    pages_dir = run / "pages"
    pages_dir.mkdir(parents=True, exist_ok=False)
    input_zip_sha256 = _sha256_bytes(upload)
    try:
        try:
            archive = zipfile.ZipFile(io.BytesIO(upload), "r")
        except zipfile.BadZipFile as exc:
            raise BatchFailure("Uploaded file is not a valid ZIP archive") from exc
        records=[]
        with archive:
            for item in _safe_members(archive):
                path=PurePosixPath(item.filename); role=_role(path)
                if role is None: continue
                data=archive.read(item)
                if len(data)!=item.file_size:
                    raise BatchFailure(f"ZIP member size mismatch: {item.filename}")
                records.append({"path":str(path),"role":role,"key":_pair_key(path,role),"data":data,"sha256":_sha256_bytes(data)})
        if not records: raise BatchFailure("ZIP contains no supported image files")
        observed_records={}; mask_records={}
        for record in records:
            target=mask_records if record["role"]=="mask" else observed_records
            if record["key"] in target: raise BatchFailure(f"Duplicate {record['role']} key: {record['key']}")
            target[record["key"]]=record
        keys=sorted(set(observed_records)|set(mask_records))
        missing_o=[k for k in keys if k not in observed_records]; missing_m=[k for k in keys if k not in mask_records]
        if missing_o or missing_m: raise BatchFailure(f"Observed/mask pairing is incomplete. Missing observed={missing_o[:20]}, missing masks={missing_m[:20]}")
        summary=[]; receipts=[]
        for key in keys:
            orc=observed_records[key]; mrc=mask_records[key]
            observed=_decode_gray(orc["data"],orc["path"]); seed=_normalise_seed(_decode_gray(mrc["data"],mrc["path"]))
            if observed.shape!=seed.shape: raise BatchFailure(f"{key}: observed/mask shape mismatch")
            receipt=_commit_historical_detector_pair(run=run,page=key,observed=observed,seed=seed,observed_record=orc,mask_record=mrc)
            receipts.append({"page":key,**receipt})
            try:
                a1r=a1_operator.run(observed=observed,reviewed_seed=seed,page=key)
                shape=observed.shape; routes=a1r["routes"]
                authority=_require_bool_page(a1r["mask"],"authoritative mask",shape,key)
                ambiguous=_require_bool_page(routes["ambiguous"],"V7.8 AMBIGUOUS",shape,key)
                horizontal=_require_bool_page(routes["horizontal"],"horizontal support",shape,key)
                vertical=_require_bool_page(routes["vertical"],"vertical support",shape,key)
                compact=_require_bool_page(routes["compact"],"compact support",shape,key)
                paper=_require_uint8_page(a1r["paper"],"paper estimate",shape,key)
                a1=_require_uint8_page(a1r["a1"],"Notebook 87 A1",shape,key)
                zero=np.zeros(shape,np.float32)
                n88=run_a5_n88(observed=observed,a1_output=a1,authoritative_mask=authority,ambiguous_mask=ambiguous,paper_estimate=paper,horizontal_support=horizontal,vertical_support=vertical,compact_support=compact,p_annotation=zero,p_print_value=zero,p_print_available=zero,eligible_mask=authority&ambiguous,config=a5_n88_config)
            except Exception as exc:
                raise BatchFailure(f"{key}: A5-N88 processing failed: {type(exc).__name__}: {exc}") from exc
            a5=_require_uint8_page(n88.output,"A5-N88 corrected page",shape,key)
            eligible=_require_bool_page(n88.eligible_mask,"A5-N88 eligibility",shape,key); clean=_require_bool_page(n88.clean_mask,"A5-N88 CLEAN",shape,key)
            if not np.array_equal(eligible,authority&ambiguous): raise BatchFailure(f"{key}: A5-N88 eligibility is not authoritative AMBIGUOUS")
            if np.any(clean&~eligible): raise BatchFailure(f"{key}: CLEAN outside eligibility")
            if np.any(a5[clean]!=paper[clean]): raise BatchFailure(f"{key}: CLEAN output is not paper estimate")
            if np.any(a5[~clean]!=a1[~clean]): raise BatchFailure(f"{key}: non-CLEAN output differs from A1")
            if np.any(a5[~authority]!=observed[~authority]): raise BatchFailure(f"{key}: outside-mask drift")
            out=pages_dir/key; out.mkdir()
            artefacts={
                "observed.png":observed,"reviewed_authoritative_seed_mask.png":seed,"prepared_dilation2_mask.png":authority,
                "paper_estimate.png":paper,"route_ambiguous.png":ambiguous,"a1_corrected.png":a1,"a5_n88_corrected.png":a5,
                "a5_n88_eligible.png":eligible,"a5_n88_clean_mask.png":clean,"a5_n88_delta_from_a1.png":a5!=a1,
            }
            for name,value in artefacts.items(): _write_png(out/name,value)
            np.save(out/"a5_n88_cleanup_probability.npy",n88.cleanup_probability)
            np.save(out/"a5_n88_fold_probability_min.npy",n88.fold_probability_min)
            np.save(out/"a5_n88_fold_probability_max.npy",n88.fold_probability_max)
            np.save(out/"a5_n88_fold_probability_std.npy",n88.fold_probability_std)
            audit={
                "page":key,"data_role":HISTORICAL_DATA_ROLE,"observed_source":orc["path"],"mask_source":mrc["path"],"shape":list(shape),
                "prepared_mask_pixels":int(authority.sum()),"ambiguous_pixels":int(ambiguous.sum()),"a5_n88_eligible_pixels":int(eligible.sum()),
                "a5_n88_final_clean_pixels":int(clean.sum()),"a5_n88_changed_from_a1_pixels":int(np.sum(a5!=a1)),
                "a5_n88_outside_mask_drift":int(np.sum(a5[~authority]!=observed[~authority])),
                "a5_n88_non_clean_a1_regression":int(np.sum(a5[~clean]!=a1[~clean])),
                "a5_n88_clean_not_equal_paper":int(np.sum(a5[clean]!=paper[clean])),
                "a1_policy_id":a1r.get("a1_policy_id",getattr(a1_operator,"a1_policy_id",None)),
                "a5_n88_policy_id":"Notebook88-contextual-safe-cleanup-alpha","a5_n88_bundle_dir":str(a5_n88_config.bundle_dir),
                "a5_n88_clean_threshold":float(a5_n88_config.clean_threshold),"a5_n88_minimum_clean_run":int(a5_n88_config.minimum_clean_run),
                "a5_n88_ensemble_reducer":a5_n88_config.ensemble_reducer,"a5_n88_fold_files":list(n88.fold_files),"a5_n88_diagnostics":n88.diagnostics,
                "observed_array_sha256":_array_sha256(observed),"seed_array_sha256":_array_sha256(seed),"a1_array_sha256":_array_sha256(a1),"a5_n88_array_sha256":_array_sha256(a5),
            }
            _write_audit_json(out/"page_audit.json",audit); summary.append(audit)
        receipt={"schema_version":EVIDENCE_SCHEMA_VERSION,"stored":True,"data_role":HISTORICAL_DATA_ROLE,"ingestion_method":HISTORICAL_INGESTION_METHOD,"pages":len(receipts),"objects":receipts}
        write_json(run/"detector_training_upload.json",receipt)
        summary_path=run/"batch_summary.csv"
        fields=list(summary[0]);
        with summary_path.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="raise"); w.writeheader(); w.writerows(summary)
        manifest={"version":"HF-04.5.1-A5-N88","created_utc":datetime.now(timezone.utc).isoformat(),"pages":len(summary),"input_zip_sha256":input_zip_sha256,"input_zip_bytes":len(upload),"a1_policy_id":getattr(a1_operator,"a1_policy_id",None),"a5_n88_policy_id":"Notebook88-contextual-safe-cleanup-alpha","a5_n88_bundle_dir":str(a5_n88_config.bundle_dir),"a5_n88_clean_threshold":float(a5_n88_config.clean_threshold),"a5_n88_minimum_clean_run":int(a5_n88_config.minimum_clean_run),"a5_n88_ensemble_reducer":a5_n88_config.ensemble_reducer,"implementation":"A1Operator.run then run_a5_n88; A1 exact fallback outside final CLEAN; CLEAN uses local paper estimate","fail_closed":True,"partial_zip_permitted":False}
        _write_audit_json(run/"batch_manifest.json",manifest)
        inventory=[]
        for fp in sorted(run.rglob("*")):
            if fp.is_file(): inventory.append({"relative_path":str(fp.relative_to(run)),"bytes":fp.stat().st_size,"sha256":_sha256_file(fp)})
        with (run/"package_inventory.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=["relative_path","bytes","sha256"]); w.writeheader(); w.writerows(inventory)
        zip_path=output_root/f"{run_id}.zip"; tmp=output_root/f".{run_id}.zip.tmp"
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            for fp in sorted(run.rglob("*")):
                if fp.is_file(): z.write(fp,str(fp.relative_to(run)))
        with zipfile.ZipFile(tmp,"r") as z:
            bad=z.testzip()
            if bad is not None: raise BatchFailure(f"Batch ZIP integrity test failed at {bad}")
        tmp.replace(zip_path)
        return zip_path
    except BatchFailure:
        raise
    except Exception as exc:
        raise BatchFailure(f"Unexpected HF-04.5.1 A5-N88 batch failure: {type(exc).__name__}: {exc}") from exc

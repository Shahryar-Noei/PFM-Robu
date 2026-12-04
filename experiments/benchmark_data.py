"""Curate the patch benchmark and seal group-disjoint splits, without fitting models.

Run from the repository root with ``python -m experiments.benchmark_data prepare``.
Raw images/archives are never modified. Target labels are kept in separate files
for the trusted curator/evaluator; split row tables contain no biological labels.
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from sklearn.model_selection import StratifiedGroupKFold

from experiments.metric_prediction.artifacts import stage_lock, token
from experiments.metric_prediction.splits import outer_plans, sample_groups

REPO = Path(__file__).resolve().parents[1]
TCGA_PATTERN = re.compile(r"TCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4}")
PARTITIONS = (
    "train",
    "reference",
    "id_test",
    "validation_geometry",
    "validation_outcome",
    "target_test",
)
ALIASES = {
    "Mayo": "Mayo Clinic",
    "Mayo Clinic - Rochester": "Mayo Clinic",
    "MSKCC": "Memorial Sloan Kettering",
    "Memorial Sloan Kettering Cancer Center": "Memorial Sloan Kettering",
    "MD Anderson": "MD Anderson Cancer Center",
    "UNC": "University of North Carolina",
}
TCGA_ARCHIVES = {
    "Lung_adenocarcinoma": "66f33d49f267bbf4feaee93f63cb5b8e",
    "Lung_squamous_cell_carcinoma": "7949f641e1ac03c7554402ff088c48fc",
    "Breast_invasive_carcinoma": "94d5694d01fef7444a79041c5b1e51b8",
    "Glioblastoma_multiforme": "63f3e13d6b80e5d3ff3e4958845b6844",
    "Brain_Lower_Grade_Glioma": "de9ebbb3e60a56655aa490f88ed949ed",
    "Uterine_Corpus_Endometrial_Carcinoma": "684c1d013e500b254f3ba35510c34452",
}
ROW_FIELDS = (
    "row",
    "sample_id",
    "path",
    "storage",
    "source_row",
    "slide_id",
    "centre",
    "centre_original",
    "group",
    "group_kind",
    "patient_id",
)


def file_hash(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def save_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def canonical_centre(value):
    return ALIASES.get(value, value)


def tcga_patient(value):
    match = TCGA_PATTERN.search(value)
    return match[0] if match else ""


def physical_group(source, slide, centre=""):
    """Use explicit patient identifiers when released; never invent patient IDs."""
    patient = tcga_patient(slide)
    if patient:
        return patient, "tcga_patient", patient
    if source == "camelyon":
        match = re.fullmatch(r"(patient_\d+)_node_\d+", slide)
        if match:
            patient = "CAMELYON17/" + match[1]
            return patient, "camelyon17_patient", patient
        return "CAMELYON16/" + slide, "slide", ""
    if source == "tolkach_esca":
        return "TOLKACH/" + slide, "released_case", ""
    raise ValueError(f"Unsupported physical group: {source}/{centre}/{slide}")


def primary_histology(diagnoses, label_map, organ=None):
    """Exclude mixed/unknown primary diagnoses instead of choosing a convenient one."""
    primary = [
        item
        for item in diagnoses
        if item.get("classification_of_tumor") == "primary"
        and (organ is None or item.get("tissue_or_organ_of_origin") == organ)
    ]
    if not primary or any(item.get("primary_diagnosis") not in label_map for item in primary):
        return ""
    labels = {label_map[item["primary_diagnosis"]] for item in primary}
    return next(iter(labels)) if len(labels) == 1 else ""


def sample(path, sample_id, slide_id, centre, group, kind, label, patient="", **extra):
    return {
        "sample_id": sample_id,
        "path": path,
        "storage": "image",
        "source_row": "",
        "slide_id": slide_id,
        "centre": canonical_centre(centre),
        "centre_original": centre,
        "group": group,
        "group_kind": kind,
        "patient_id": patient,
        "label": label,
        **extra,
    }


class Curator:
    def __init__(self, root, config, metadata):
        self.root = root
        self.config = config
        self.metadata = metadata
        self.exclusions = Counter()
        self.reserved = {}
        self.pathorob = {}
        self.ccrcc = []
        self.tcgaut = []
        self.raw_patient_sets = {}

    def exclude(self, task, row, reason):
        self.exclusions[(task, reason, row["centre"], row["label"], row["group"])] += 1

    def load(self):
        for cohort in ("camelyon", "tcga"):
            rows = []
            for path in sorted((self.root / "Data/PathoROB" / cohort / "data").glob("*.parquet")):
                columns = ["slide_id", "patch_id", "biological_class", "medical_center"]
                for index, record in enumerate(pq.read_table(path, columns=columns).to_pylist()):
                    slide = record["slide_id"]
                    group, kind, patient = physical_group(cohort, slide, record["medical_center"])
                    rows.append(
                        sample(
                            str(path.relative_to(self.root)),
                            slide + "/" + record["patch_id"],
                            slide,
                            record["medical_center"],
                            group,
                            kind,
                            record["biological_class"],
                            patient,
                            storage="parquet",
                            source_row=index,
                        )
                    )
            if not rows:
                raise ValueError(f"Missing PathoROB collection: {cohort}")
            self.pathorob[cohort] = rows
        pathorob_patients = {
            row["patient_id"]
            for rows in self.pathorob.values()
            for row in rows
            if row["patient_id"].startswith("TCGA-")
        }
        self.reserved["pathorob_archive"] = pathorob_patients
        self.raw_patient_sets["PathoROB TCGA archive"] = pathorob_patients
        self.ccrcc = self.load_ccrcc()
        ccrcc_patients = {r["patient_id"] for r in self.ccrcc if r["patient_id"]}
        self.reserved["ccrcc_archive"] = ccrcc_patients
        self.raw_patient_sets["CCRCC TCGA archive"] = ccrcc_patients
        cohorts = set(TCGA_ARCHIVES)
        self.tcgaut = [
            row
            for row in read_csv(self.root / "Data/TCGA-UT/train_val_test_split.csv")
            if row["case"] in cohorts
            and Path(row["path"]).parts[1] == str(self.config["tcga_ut_resolution"])
        ]
        self.raw_patient_sets["TCGA-UT downloaded cohorts"] = {r["patient"] for r in self.tcgaut}

    def load_ccrcc(self):
        rows = []
        base = self.root / "Data/CCRCC/tissue_classification"
        for path in sorted(base.rglob("*.png")):
            label = path.relative_to(base).parts[0]
            patient = tcga_patient(path.name)
            if patient:
                centre = self.metadata["tcga_tss"][patient.split("-")[1]]
                group, kind = patient, "tcga_patient"
                slide = patient
            else:
                match = re.search(r"ML\d+", path.name) or re.match(r"FIMM_\d+", path.name)
                if not match:
                    raise ValueError(f"Unknown Helsinki specimen naming: {path.name}")
                slide = match[0]
                group, kind = "CCRCC_HEL/" + slide, "helsinki_specimen"
                centre = "Helsinki University Hospital"
            rows.append(
                sample(
                    str(path.relative_to(self.root)),
                    str(path.relative_to(base)),
                    slide,
                    centre,
                    group,
                    kind,
                    label,
                    patient,
                )
            )
        if not rows:
            raise ValueError("No extracted CCRCC patches")
        return rows

    def candidates(self, name, spec):
        adapter = spec["adapter"]
        if adapter == "pathorob":
            return self.pathorob[spec["source"]]
        if adapter == "ccrcc":
            return self.ccrcc
        if adapter == "amibr":
            return self.amibr(name)
        if adapter == "histopantum":
            return self.histopantum()
        if adapter == "tcgaut":
            return self.tcga_ut(spec)
        raise ValueError(f"Unknown adapter {adapter}")

    def amibr(self, task):
        base = self.root / "Data/AMi-Br/AMi-Br-main"
        rows = []
        for item in read_csv(base / "AMI-BR.csv"):
            if item["majority_atypical"] not in ("True", "False"):
                raise ValueError("Unexpected AMi-Br consensus label")
            label = "atypical" if item["majority_atypical"] == "True" else "normal"
            match = re.match(r"^(\d+)", item["slide"])
            if match is None:
                raise ValueError(f"Unknown AMi-Br case identifier: {item['slide']}")
            case = int(match[1])
            centre = "TUPAC_C1_UMCU" if case <= 23 else ("TUPAC_C2" if case <= 47 else "TUPAC_C3")
            stem = item["dataset"] + "_" + item["uid"]
            row = sample(
                str((base / "patches" / label / (stem + ".png")).relative_to(self.root)),
                stem,
                item["slide"],
                centre,
                f"{item['dataset']}/{case:03d}",
                "source_case",
                label,
            )
            if item["dataset"] != "TUPAC16":
                row["centre"] = "MIDOG21 (excluded)"
                self.exclude(task, row, "not_TUPAC16")
            elif case == 48:
                self.exclude(task, row, "ambiguous_TUPAC_centre_boundary_48")
            else:
                rows.append(row)
        return rows

    def histopantum(self):
        rows = []
        base = self.root / "Data/HISTOPANTUM/ovarian"
        for path in sorted(base.rglob("*.jpg")):
            patient = tcga_patient(path.name)
            if not patient:
                raise ValueError(f"Missing TCGA barcode: {path}")
            centre = self.metadata["tcga_tss"][patient.split("-")[1]]
            label = {"tumor": "tumour", "non-tumor": "non-tumour"}.get(
                path.parent.name, path.parent.name
            )
            rows.append(
                sample(
                    str(path.relative_to(self.root)),
                    str(path.relative_to(base)),
                    path.stem.rsplit("_", 2)[0],
                    centre,
                    patient,
                    "tcga_patient",
                    label,
                    patient,
                )
            )
        self.raw_patient_sets["HISTOPANTUM ovarian"] = {r["patient_id"] for r in rows}
        return rows

    def tcga_ut(self, spec):
        rows = []
        for item in self.tcgaut:
            if item["case"] not in spec["cohorts"]:
                continue
            patient = tcga_patient(item["path"])
            if patient != item["patient"]:
                raise ValueError("TCGA-UT filename/metadata patient mismatch")
            centre = self.metadata["tcga_tss"].get(item["facility"], "unknown")
            if "clinical_project" in spec:
                diagnoses = self.metadata["clinical"][spec["clinical_project"]].get(patient, [])
                label = primary_histology(
                    diagnoses, spec["diagnosis_labels"], spec.get("clinical_organ")
                )
            else:
                label = spec["cohort_labels"][item["case"]]
            rows.append(
                sample(
                    "Data/TCGA-UT/" + item["path"],
                    item["path"],
                    Path(item["path"]).parent.name,
                    centre,
                    patient,
                    "tcga_patient",
                    label,
                    patient,
                )
            )
        return rows

    def select(self, name, spec):
        candidates = self.candidates(name, spec)
        selected = []
        for row in candidates:
            reason = ""
            # Remove entire overlapping patients, including their other classes/slides.
            for reserve in spec.get("exclude_tcga", []):
                if row["patient_id"] and row["patient_id"] in self.reserved[reserve]:
                    reason = "overlap_with_" + reserve
                    break
            if not reason and not row["label"]:
                reason = "missing_or_ambiguous_primary_histology"
            if not reason and row["label"] not in spec["classes"]:
                reason = "outside_task_classes"
            if not reason and row["centre"] not in spec["centres"]:
                reason = "outside_selected_centres"
            if reason:
                self.exclude(name, row, reason)
            else:
                selected.append(row)
        if not selected or len({r["sample_id"] for r in selected}) != len(selected):
            raise ValueError(f"Empty task or duplicate sample IDs: {name}")
        observed = {r["centre"] for r in selected}
        if observed != set(spec["centres"]):
            missing = set(spec["centres"]) - observed
            raise ValueError(f"Missing configured centres: {name}, {missing}")
        if len(observed) < 3:
            raise ValueError(f"At least three centres are required: {name}")
        by_group = defaultdict(set)
        for row in selected:
            by_group[row["group"]].add(row["centre"])
            path = self.root / row["path"]
            if not path.is_file():
                raise FileNotFoundError(path)
        if any(len(value) != 1 for value in by_group.values()):
            raise ValueError(f"One physical group spans centres in {name}")
        # Existing cohorts remain comparable; new cohorts must meet the audited thresholds.
        for centre in spec["centres"]:
            for label in spec["classes"]:
                part = [r for r in selected if r["centre"] == centre and r["label"] == label]
                if not part:
                    raise ValueError(f"Missing class: {name}/{centre}/{label}")
                if spec["adapter"] != "pathorob" and (
                    len({r["group"] for r in part}) < self.config["minimum_groups_per_class"]
                    or len(part) < self.config["minimum_patches_per_class"]
                ):
                    raise ValueError(f"Insufficient centre/class support: {name}/{centre}/{label}")
        return selected


def source_cv(labels, groups, train, classes, seed, maximum=3, minimum=2):
    expected = set(range(classes))
    for folds in range(min(maximum, len(np.unique(groups[train]))), minimum - 1, -1):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        parts = list(splitter.split(np.zeros(len(train)), labels[train], groups[train]))
        if all(set(labels[train[a]]) == set(labels[train[b]]) == expected for a, b in parts):
            return [(train[a], train[b]) for a, b in parts]
    raise ValueError("No source-only grouped CV with all classes in every fold")


def validate_plan(plan, centres, groups, labels, classes):
    arrays = [plan[key] for key in PARTITIONS]
    all_rows = np.concatenate(arrays)
    if len(all_rows) != len(labels) or not np.array_equal(
        np.sort(all_rows), np.arange(len(labels))
    ):
        raise ValueError("Splits must cover every row exactly once")
    for key, indices in zip(PARTITIONS, arrays, strict=True):
        if set(labels[indices]) != set(range(classes)):
            raise ValueError(f"Split lacks a class: {key}")
    group_sets = [set(groups[indices]) for indices in arrays]
    if any(a & b for a, b in combinations(group_sets, 2)):
        raise ValueError("Physical group/patient leakage between partitions")
    target, validation = plan["target"], plan["validation"]
    if target == validation:
        raise ValueError("Target and validation centres must differ")
    for key in PARTITIONS[:3]:
        if {target, validation} & set(centres[plan[key]]):
            raise ValueError("Held-out centre in source partition")
    for key in ("validation_geometry", "validation_outcome"):
        if set(centres[plan[key]]) != {validation}:
            raise ValueError("Validation rows must come from the held-out validation centre")
    if not np.array_equal(plan["target_test"], np.flatnonzero(centres == target)):
        raise ValueError("Target partition must contain the entire target centre")


def validate_between_tasks(tasks):
    owners = {}
    for name, rows in tasks.items():
        for group in {row["group"] for row in rows}:
            if group in owners and owners[group] != name:
                raise ValueError(
                    f"Cross-task physical-group overlap: {group}: {owners[group]}, {name}"
                )
            owners[group] = name
    return len(owners)


def write_task(folder, task, spec, rows, settings):
    folder.mkdir(parents=True, exist_ok=True)
    classes = spec["classes"]
    labels = np.array([classes.index(row["label"]) for row in rows], dtype=np.int64)
    groups = np.array([row["group"] for row in rows])
    centres = np.array([row["centre"] for row in rows])
    save_csv(
        folder / "rows.csv",
        [
            {key: index if key == "row" else row[key] for key in ROW_FIELDS}
            for index, row in enumerate(rows)
        ],
        list(ROW_FIELDS),
    )
    for centre in spec["centres"]:
        indices = np.flatnonzero(centres == centre)
        (folder / "labels").mkdir(exist_ok=True)
        np.savez_compressed(
            folder / "labels" / f"{token(centre)}.npz", indices=indices, y=labels[indices]
        )
    plan_rows, plans = [], []
    for plan in outer_plans(centres, groups, labels, len(classes), settings["seeds"]):
        validate_plan(plan, centres, groups, labels, len(classes))
        key = f"s{plan['seed']}-{object_hash([plan['target'], plan['validation']])[:16]}"
        arrays = {part: plan[part] for part in PARTITIONS}
        cv = source_cv(
            labels,
            groups,
            plan["train"],
            len(classes),
            plan["seed"],
            settings["source_cv_folds"],
            settings["source_cv_minimum_folds"],
        )
        cv_arrays = {}
        for i, (a, b) in enumerate(cv):
            if set(groups[a]) & set(groups[b]):
                raise ValueError("Physical group leakage in source CV")
            cv_arrays[f"train_{i}"] = a
            cv_arrays[f"validation_{i}"] = b
        (folder / "splits").mkdir(exist_ok=True)
        (folder / "source_cv").mkdir(exist_ok=True)
        np.savez_compressed(folder / "splits" / (key + ".npz"), **arrays)
        np.savez_compressed(folder / "source_cv" / (key + ".npz"), **cv_arrays)
        summary = {
            "key": key,
            "seed": int(plan["seed"]),
            "target": plan["target"],
            "validation": plan["validation"],
            "source_cv_folds": len(cv),
            "counts": {part: len(indices) for part, indices in arrays.items()},
            "groups": {part: len(set(groups[indices])) for part, indices in arrays.items()},
        }
        plans.append(summary)
        for part, indices in arrays.items():
            plan_rows.append(
                {
                    "task": task,
                    "split": key,
                    "seed": plan["seed"],
                    "target": plan["target"],
                    "validation": plan["validation"],
                    "partition": part,
                    "patches": len(indices),
                    "groups": len(set(groups[indices])),
                    "source_cv_folds": len(cv),
                }
            )
    return plans, plan_rows


def balanced_group_partition(
    indices, groups, labels, classes, seed, fractions, minimum=2, minimum_training_retention=0.0
):
    """Allocate whole patients using class counts, before any patch sampling.

    Minimize absolute deviation from the requested patch fraction in each class.
    Each class contributes equally, irrespective of its abundance. A seeded,
    negligible tie-break chooses among equivalent allocations. No features,
    predictions or downstream scores enter this optimization.
    """
    indices = np.asarray(indices, dtype=np.int64)
    fractions = np.asarray(fractions, dtype=float)
    if not len(indices) or np.any(labels[indices] < 0) or np.any(labels[indices] >= classes):
        raise ValueError("Cannot allocate empty or biologically unlabeled data")
    if (
        np.any(fractions <= 0)
        or not np.isclose(fractions.sum(), 1)
        or minimum < 1
        or not 0 <= minimum_training_retention <= 1
    ):
        raise ValueError("Invalid balanced patient allocation settings")
    patients, inverse = np.unique(groups[indices], return_inverse=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(patients))
    patients = patients[order]
    inverse = np.argsort(order)[inverse]
    counts = np.zeros((len(patients), classes), dtype=np.int64)
    np.add.at(counts, (inverse, labels[indices]), 1)
    totals = counts.sum(axis=0)
    roles = len(fractions)
    if np.any(np.sum(counts > 0, axis=0) < roles):
        raise ValueError("Too few independent patients per class for disjoint partitions")
    # Binary patient/role assignments followed by continuous absolute deviations.
    assignments = len(patients) * roles
    variables = assignments + classes * roles
    matrix = lil_matrix((len(patients) + 3 * classes * roles, variables))
    lower, upper = [], []
    for patient in range(len(patients)):
        matrix[patient, patient * roles : (patient + 1) * roles] = 1
        lower.append(1)
        upper.append(1)
    row = len(patients)
    for role, fraction in enumerate(fractions):
        for label in range(classes):
            columns = np.arange(len(patients)) * roles + role
            deviation = assignments + role * classes + label
            target = fraction * totals[label]
            matrix[row, columns] = counts[:, label]
            matrix[row, deviation] = -1
            lower.append(-np.inf)
            upper.append(target)
            matrix[row + 1, columns] = -counts[:, label]
            matrix[row + 1, deviation] = -1
            lower.append(-np.inf)
            upper.append(-target)
            matrix[row + 2, columns] = counts[:, label]
            floor = minimum
            if role == 0 and minimum_training_retention:
                floor = max(
                    floor, int(np.ceil(minimum_training_retention * fraction * totals.min()))
                )
            lower.append(floor)
            upper.append(np.inf)
            row += 3
    objective = np.concatenate(
        [
            rng.uniform(-1, 1, assignments) * 1e-7 / max(1, len(patients)),
            np.tile(1 / totals, roles),
        ]
    )
    result = milp(
        objective,
        integrality=np.r_[np.ones(assignments), np.zeros(classes * roles)],
        bounds=Bounds(
            np.zeros(variables), np.r_[np.ones(assignments), np.full(classes * roles, np.inf)]
        ),
        constraints=LinearConstraint(matrix.tocsc(), lower, upper),
        options={"time_limit": 10.0, "mip_rel_gap": 0.01},
    )
    if result.x is None or result.status not in (0, 1):
        raise ValueError(f"No supported patient allocation: {result.message}")
    assigned = result.x[:assignments].reshape(len(patients), roles)
    if not np.allclose(assigned, np.rint(assigned), atol=1e-5) or not np.all(
        np.rint(assigned).sum(axis=1) == 1
    ):
        raise ValueError("Patient allocation solver returned a non-integral assignment")
    allocation = np.argmax(assigned, axis=1)
    parts = [np.sort(indices[allocation[inverse] == role]) for role in range(roles)]
    for role, part in enumerate(parts):
        floor = minimum
        if role == 0 and minimum_training_retention:
            floor = max(
                floor, int(np.ceil(minimum_training_retention * fractions[role] * totals.min()))
            )
        if np.any(np.bincount(labels[part], minlength=classes) < floor):
            raise ValueError("Patient allocation violates its minimum support constraints")
    return parts, {
        "seed": int(seed),
        "patients": len(patients),
        "status": int(result.status),
        "message": result.message,
        "relative_gap": float(result.mip_gap),
        "class_fraction_absolute_error": float(
            sum(
                np.abs(np.bincount(labels[part], minlength=classes) / totals - fraction).sum()
                for part, fraction in zip(parts, fractions, strict=True)
            )
        ),
    }


def balance_task(cohort, destination, options, probe_settings):
    """Trusted curation: allocate full patients, then balance each partition once.

    Indices retain the original feature-row numbering, so no embeddings are copied.
    This function may read target labels for benchmark construction; the predictor
    and selectors still receive only their explicitly permitted development labels.
    """
    seed = options["seed"]
    labels = cohort.label_values(np.arange(len(cohort.rows)))
    centres, groups, classes = cohort.centres, cohort.groups, cohort.classes
    domains = cohort.spec["centres"]
    cells = {
        (d, c): np.flatnonzero((centres == d) & (labels == c))
        for d in domains
        for c in range(classes)
    }
    quota = min(map(len, cells.values()))
    if quota < options["minimum_patches_per_cell"]:
        raise ValueError(f"Insufficient class-centre support: {cohort.folder.name}")
    # Only targets use a fixed cross-centre pool. Development allocation always
    # sees every original patient/patch, never this downsampled target pool.
    target_pool = np.sort(
        np.concatenate(
            [sample_groups(rows, groups, quota, seed + i) for i, rows in enumerate(cells.values())]
        )
    )
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "target_pool.npz", indices=target_pool)
    centre_counts = [
        {
            "centre": d,
            "class": cohort.spec["classes"][c],
            "available_patches": len(cell),
            "available_groups": len(np.unique(groups[cell])),
            "target_patches": quota,
        }
        for (d, c), cell in cells.items()
    ]

    allocations = {}
    training_retention = options.get("minimum_training_retention", 0.5)

    def supported_parts(centre, split_seed, fractions):
        key = (centre, split_seed, fractions)
        if key not in allocations:
            rows = np.flatnonzero(centres == centre)
            try:
                parts, diagnostic = balanced_group_partition(
                    rows,
                    groups,
                    labels,
                    classes,
                    seed + split_seed,
                    fractions,
                    options["minimum_patches_per_cell"],
                    training_retention if len(fractions) == 3 else 0.0,
                )
            except ValueError as error:
                raise ValueError(f"{cohort.folder.name}/{centre}: {error}") from error
            allocations[key] = (
                parts,
                {**diagnostic, "centre": centre, "fractions": list(fractions)},
            )
        return allocations[key][0]

    plans, partition_counts = [], []
    for original in cohort.spec["plans"]:
        split_seed = original["seed"]
        target, validation = original["target"], original["validation"]
        source = [d for d in domains if d not in (target, validation)]
        # Require class coverage within each centre's group partitions, rather
        # than accepting coverage only after pooling unequal source centres.
        source_parts = [[], [], []]
        for d in source:
            parts = supported_parts(d, split_seed, (0.6, 0.2, 0.2))
            for selected, rows in zip(source_parts, parts, strict=True):
                selected.extend(rows.tolist())
        geometry, outcome = supported_parts(
            validation,
            split_seed + 10000,
            (0.5, 0.5),
        )
        arrays = {
            "train": np.asarray(source_parts[0], dtype=np.int64),
            "reference": np.asarray(source_parts[1], dtype=np.int64),
            "id_test": np.asarray(source_parts[2], dtype=np.int64),
            "validation_geometry": geometry,
            "validation_outcome": outcome,
            "target_test": target_pool[centres[target_pool] == target],
        }
        for part, rows in arrays.items():
            ds = (
                source
                if part in PARTITIONS[:3]
                else [target if part == "target_test" else validation]
            )
            available = [
                rows[(centres[rows] == d) & (labels[rows] == c)] for d in ds for c in range(classes)
            ]
            n = min(map(len, available))
            if n < options["minimum_patches_per_cell"]:
                raise ValueError(
                    f"Insufficient balanced partition: {cohort.folder.name}/"
                    f"{original['key']}/{part}: {n} patches per cell"
                )
            ideal = min(len(cells[d, c]) for d in ds for c in range(classes))
            ideal *= {
                "train": 0.6,
                "reference": 0.2,
                "id_test": 0.2,
                "validation_geometry": 0.5,
                "validation_outcome": 0.5,
                "target_test": 1.0,
            }[part]
            if part == "train" and n + 1e-9 < training_retention * ideal:
                raise ValueError("Balanced training quota is below the retention safeguard")
            if n < 20:
                logging.getLogger(__name__).warning(
                    "%s/%s/%s: only %d patches per class-centre cell; "
                    "patient support limits exact balancing",
                    cohort.folder.name,
                    original["key"],
                    part,
                    n,
                )
            selected_cells = [
                sample_groups(cell, groups, n, seed + split_seed * 1009 + j)
                for j, cell in enumerate(available)
            ]
            arrays[part] = np.sort(np.concatenate(selected_cells))
            partition_counts.extend(
                {
                    "split": original["key"],
                    "seed": split_seed,
                    "target": target,
                    "validation": validation,
                    "partition": part,
                    "centre": d,
                    "class": cohort.spec["classes"][c],
                    "patches": n,
                    "available_patches": len(cell),
                    "selected_groups": len(np.unique(groups[selected])),
                    "available_groups": len(np.unique(groups[cell])),
                    "ideal_patches_per_cell": ideal,
                    "retention_of_ideal": n / ideal,
                }
                for (d, c), cell, selected in zip(
                    [(d, c) for d in ds for c in range(classes)],
                    available,
                    selected_cells,
                    strict=True,
                )
            )
        # Validate against the selected rows only; discarded rows remain solely
        # as feature-storage backing and never enter fitting or metric scoring.
        active = np.sort(np.concatenate(list(arrays.values())))
        remapped = {k: np.searchsorted(active, v) for k, v in arrays.items()}
        validate_plan(
            {**remapped, "target": target, "validation": validation},
            centres[active],
            groups[active],
            labels[active],
            classes,
        )
        cv = source_cv(
            labels, groups, arrays["train"], classes, split_seed, probe_settings["cv_folds"], 2
        )
        for sub in ("splits", "source_cv"):
            (destination / sub).mkdir(exist_ok=True)
        np.savez_compressed(destination / "splits" / (original["key"] + ".npz"), **arrays)
        cv_arrays = {
            f"{kind}_{i}": rows
            for i, pair in enumerate(cv)
            for kind, rows in zip(("train", "validation"), pair, strict=True)
        }
        np.savez_compressed(destination / "source_cv" / (original["key"] + ".npz"), **cv_arrays)
        plans.append(
            {
                **original,
                "source_cv_folds": len(cv),
                "counts": {k: len(v) for k, v in arrays.items()},
                "groups": {k: len(np.unique(groups[v])) for k, v in arrays.items()},
            }
        )
    save_csv(destination / "centre_summary.csv", centre_counts)
    save_csv(destination / "partition_summary.csv", partition_counts)
    save_json(
        destination / "balance.json",
        {
            "protocol": "full_patient_allocation_then_single_partition_balance_v2",
            "seed": seed,
            "target_patches_per_cell": quota,
            "target_pool_patches": len(target_pool),
            "minimum_training_retention": training_retention,
            "allocations": [diagnostic for _, diagnostic in allocations.values()],
            "feature_storage_rows": len(cohort.rows),
            "target_labels_used_by_curator": True,
            "target_labels_available_to_selectors": False,
            "case_counts_matched": False,
            "note": "Allocate all patients before development sampling; balance once "
            "without replacement within each role. Quotas differ by role/episode. "
            "Case counts need not match; target sampling is fixed across seeds.",
        },
    )
    return {
        **cohort.spec,
        "plans": plans,
        "balanced_target_rows": len(target_pool),
        "balanced_target_patches_per_cell": quota,
    }


def verify_downloads(root):
    """Check official TCGA-UT checksums and all released extraction filenames/sizes."""
    report = []
    for cohort, expected in TCGA_ARCHIVES.items():
        archive = root / "Data/TCGA-UT" / (cohort + ".zip")
        actual = file_hash(archive, "md5")
        if actual != expected:
            raise ValueError(f"Archive checksum mismatch: {archive}")
        report.append({"path": str(archive.relative_to(root)), "md5": actual})
        print(f"Verified download: {cohort}", flush=True)
    archives = [root / "Data/TCGA-UT" / (name + ".zip") for name in TCGA_ARCHIVES]
    archives += [
        root / "Data/CCRCC/tissue_classification.zip",
    ]
    for archive in archives:
        with zipfile.ZipFile(archive) as handle:
            entries = [entry for entry in handle.infolist() if not entry.is_dir()]
            for entry in entries:
                path = archive.parent / entry.filename
                if not path.is_file() or path.stat().st_size != entry.file_size:
                    raise ValueError(f"Missing/incomplete extracted image: {path}")
        report.append({"path": str(archive.relative_to(root)), "extracted_files": len(entries)})
    archive = root / "Data/HISTOPANTUM/ovarian.tar.gz"
    checksum = file_hash(archive, "md5")
    if checksum != "37d975de8e107e1dcccb7afa6ae7a448":
        raise ValueError("HISTOPANTUM ovarian archive checksum mismatch")
    count = 0
    with tarfile.open(archive, "r:gz") as handle:
        for entry in handle:
            if not entry.isfile():
                continue
            path = archive.parent / entry.name
            if not path.is_file() or path.stat().st_size != entry.size:
                raise ValueError(f"Missing/incomplete extracted image: {path}")
            count += 1
    report.append(
        {"path": str(archive.relative_to(root)), "md5": checksum, "extracted_files": count}
    )
    return report


def report_text(summary, centre_rows, split_rows, manifest, exclusions):
    lines = [
        "# Patch benchmark data and splits",
        "",
        "Preparation only: no embeddings, classifiers, calibration or metric scores were run.",
        "",
        "## Retained tasks",
        "",
        "| Task | Classes | Centres/domains | Patches | Patient/case/slide groups "
        "| Settings | Episodes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['title']} | {row['classes']} | {row['centres']} | {row['patches']:,} | "
            f"{row['groups']:,} | {row['settings']} | {row['episodes']} |"
        )
    lines += [
        "",
        f"Total: **{sum(r['patches'] for r in summary):,} patches**, "
        f"**{sum(r['groups'] for r in summary):,} distinct physical groups**, "
        f"**{sum(r['settings'] for r in summary)} centre-pair settings**, "
        f"**{sum(r['episodes'] for r in summary)} episodes** across {len(summary)} tasks.",
        "",
        "Counts are unique retained samples, not multiplied by seeds, models or resolutions. "
        "Physical groups are not all confirmed patients; see the limitations below.",
        "",
        "## Split protocol",
        "",
        "Every ordered pair of distinct centres is used as (target T, validation V), "
        "with seeds 0, 1, 2, 3, 4. All remaining centres form the source pool.",
        "",
        "- Source groups: 60% training, 20% reference/calibration, 20% source-ID test, "
        "rounded separately within each source centre.",
        "- Validation-centre groups: 50% geometry/calibration, 50% outcome validation.",
        "- Target: the entire target centre, with biological labels withheld from selectors.",
        "- Class coverage is required in all six partitions. A fixed sequence of up to "
        "500 group-only assignments is checked by the trusted curator.",
        "- Source-only StratifiedGroupKFold is saved for each episode: 3 folds, with the "
        "existing 2-fold fallback when 3 folds cannot preserve every class.",
        "- No sample or physical group crosses partitions within an episode. Repeated "
        "seeds and centre rotations are dependent evaluations, not independent cohorts.",
        "",
        "Rows contain no biological labels. Labels are stored separately by centre for "
        "the trusted training/evaluation interfaces. This is logical information isolation, "
        "not an operating-system access restriction.",
        "",
        "## Partition sizes across episodes",
        "",
        "Ranges below give min–max patches / physical groups over the task's episodes. "
        "Exact counts for every episode are in `split_summary.csv`.",
        "",
        "| Task | Source train | Source reference | Source-ID test | V geometry "
        "| V outcome | Target |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary:
        cells = []
        for part in PARTITIONS:
            values = [r for r in split_rows if r["task"] == row["task"] and r["partition"] == part]
            cells.append(
                f"{min(r['patches'] for r in values):,}–{max(r['patches'] for r in values):,} / "
                f"{min(r['groups'] for r in values)}–{max(r['groups'] for r in values)}"
            )
        lines.append("| " + row["task"] + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Overlap removal",
        "",
        "Priority: preserve the existing PathoROB panel; exclude every patient found anywhere "
        "in its downloaded TCGA archive from the new TCGA-derived cohorts. Reserve every "
        "CCRCC TCGA patient for CCRCC, including patients outside its selected centres/classes. "
        "TCGA-UT and HISTOPANTUM exclude both reserved collections. This conservative policy "
        "also protects later expansion of the existing collections.",
        "",
        "Zero overlapping recoverable physical identifiers remain across the selected tasks. "
        "`overlap_before.csv` records original TCGA collection overlaps; `excluded_groups.csv` "
        "lists exact excluded identifiers and reasons. Unlinkable anonymised sources cannot "
        "be certified patient-disjoint across collections merely by comparing strings.",
        "",
        "| Task | Exclusion reason | Patches removed | Physical groups removed |",
        "|---|---|---:|---:|",
    ]
    grouped = defaultdict(lambda: {"patches": 0, "groups": set()})
    for row in exclusions:
        item = grouped[(row["task"], row["reason"])]
        item["patches"] += row["patches"]
        item["groups"].add(row["group"])
    for (task, reason), value in sorted(grouped.items()):
        lines.append(f"| {task} | {reason} | {value['patches']:,} | {len(value['groups']):,} |")
    lines += ["", "## Task definitions and limitations", ""]
    for row in summary:
        spec = manifest["cohorts"][row["task"]]
        lines += [
            f"### {row['task']}",
            "",
            f"Classes: {', '.join(spec['classes'])}.",
            "",
            spec["note"],
            "",
            "Centres/domains: " + "; ".join(spec["centres"]) + ".",
            "",
            "Grouping: "
            + "; ".join(f"{k}: {v}" for k, v in row["group_kinds"].items())
            + " physical groups.",
            "",
            f"Source CV: {row['three_fold_episodes']} episodes with 3 folds, "
            f"{row['two_fold_episodes']} with 2 folds.",
            "",
        ]
    lines += [
        "- TCGA-UT uses resolution 0 only. The six resolutions of a tissue location are "
        "not counted six times. Breast/endometrial histology is inherited by expert-selected "
        "tumour crops from unambiguous primary GDC diagnoses.",
        "- TCGA-UT release stain-normalisation status is unresolved; preparation applies "
        "no stain normalisation and does not change pixels or field of view.",
        "- CAMELYON17 node slides now share their released patient group. CAMELYON16 "
        "has slide IDs without a released patient mapping in the local PathoROB data.",
        "- The original pan-cancer IGC domain is a pooled tissue source, not a single "
        "certified hospital.",
        "- Helsinki CCRCC groups are conservative specimen identifiers, not 64 confirmed "
        "patients inferred from the number of original slides/ROIs.",
        "- Cell crops and tissue patches have different fields of view. Resizing does not "
        "restore missing tissue context; this preparation does not perform model preprocessing.",
        "- BraTS-Path and the optional overlapping LGG histology task are not included.",
        "- Grouped Camelyon patient handling changes the new splits relative to the "
        "old slide-grouped experiment. Previously computed outcomes must not be presented "
        "as evaluations of these new splits; old embeddings can still be reused by sample ID.",
        "",
        "## Centre/class support",
        "",
        "| Task | Centre/domain | Class | Patches | Physical groups |",
        "|---|---|---|---:|---:|",
    ]
    for row in centre_rows:
        lines.append(
            f"| {row['task']} | {row['centre']} | {row['class']} | "
            f"{row['patches']:,} | {row['groups']} |"
        )
    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        ".Robu/bin/python -m experiments.benchmark_data prepare",
        "```",
        "",
        "`manifest.json` records frozen metadata, input identities, configuration "
        "and all prepared-artifact hashes. Repeating preparation reuses only a verified "
        "bundle with identical configuration, code, metadata and inputs.",
        "",
    ]
    return "\n".join(lines)


def input_files(root, metadata_path):
    files = [
        metadata_path,
        root / "Data/TCGA-UT/train_val_test_split.csv",
        root / "Data/CCRCC/tissue_classification.zip",
        root / "Data/HISTOPANTUM/ovarian.tar.gz",
    ]
    files += sorted((root / "Data/PathoROB").glob("*/data/*.parquet"))
    files += [root / "Data/TCGA-UT" / (name + ".zip") for name in TCGA_ARCHIVES]
    return {
        str(p.relative_to(root)): {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for p in files
    }


def verify_bundle(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for relative, checksum in manifest["files"].items():
        if file_hash(folder / relative) != checksum:
            raise ValueError(f"Prepared artifact modified: {relative}")
    return manifest


def _prepare(config_path):
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    root = (config_path.parent / config["root"]).resolve()
    metadata_path = root / config["metadata"]
    metadata = json.loads(metadata_path.read_text())
    identity = {
        "config": config,
        "metadata_sha256": file_hash(metadata_path),
        "code_sha256": file_hash(Path(__file__)),
        "split_code_sha256": file_hash(REPO / "experiments/metric_prediction/splits.py"),
        "inputs": input_files(root, metadata_path),
        "numpy_version": np.__version__,
    }
    # Record sklearn because it defines the saved inner CV assignments.
    import sklearn

    identity["sklearn_version"] = sklearn.__version__
    output = root / config["output"] / ("prepared-" + object_hash(identity)[:12])
    if (output / "manifest.json").is_file():
        manifest = verify_bundle(output)
        if manifest["identity"] != identity:
            raise ValueError("Identity collision")
        print(f"Reused verified prepared bundle: {output}")
        return output
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        # Only this preparer's exact unsealed staging directory can be replaced.
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    downloads = verify_downloads(root)
    curator = Curator(root, config, metadata)
    curator.load()
    tasks = {name: curator.select(name, spec) for name, spec in config["tasks"].items()}
    unique_groups = validate_between_tasks(tasks)
    manifest = {
        "identity": identity,
        "cohorts": {},
        "downloads": downloads,
        "metadata_sources": metadata["sources"],
        "unique_physical_groups": unique_groups,
        "cross_task_identifier_overlap": 0,
        "files": {},
    }
    summaries, centre_rows, split_rows = [], [], []
    for name, spec in config["tasks"].items():
        rows = tasks[name]
        plans, exact_counts = write_task(temporary / "prepared" / name, name, spec, rows, config)
        split_rows.extend(exact_counts)
        kinds = Counter()
        for group in sorted({r["group"] for r in rows}):
            kinds[next(r["group_kind"] for r in rows if r["group"] == group)] += 1
        summaries.append(
            {
                "task": name,
                "title": spec["title"],
                "classes": len(spec["classes"]),
                "centres": len(spec["centres"]),
                "patches": len(rows),
                "groups": len({r["group"] for r in rows}),
                "known_patient_ids": len({r["patient_id"] for r in rows if r["patient_id"]}),
                "group_kinds": dict(kinds),
                "settings": len(spec["centres"]) * (len(spec["centres"]) - 1),
                "episodes": len(plans),
                "three_fold_episodes": sum(p["source_cv_folds"] == 3 for p in plans),
                "two_fold_episodes": sum(p["source_cv_folds"] == 2 for p in plans),
            }
        )
        manifest["cohorts"][name] = {
            "title": spec["title"],
            "classes": spec["classes"],
            "centres": spec["centres"],
            "rows": len(rows),
            "note": spec["note"],
            "plans": plans,
            "labels": {centre: f"labels/{token(centre)}.npz" for centre in spec["centres"]},
        }
        for centre in spec["centres"]:
            for label in spec["classes"]:
                part = [r for r in rows if r["centre"] == centre and r["label"] == label]
                centre_rows.append(
                    {
                        "task": name,
                        "centre": centre,
                        "class": label,
                        "patches": len(part),
                        "groups": len({r["group"] for r in part}),
                    }
                )
        print(
            f"Prepared {name}: {len(rows):,} patches; {summaries[-1]['groups']} groups; "
            f"{len(plans)} episodes",
            flush=True,
        )
    exclusions = [
        {
            "task": task,
            "reason": reason,
            "centre": centre,
            "class": label,
            "group": group,
            "patches": count,
        }
        for (task, reason, centre, label, group), count in sorted(curator.exclusions.items())
    ]
    overlaps = []
    for a, b in combinations(sorted(curator.raw_patient_sets), 2):
        shared = sorted(curator.raw_patient_sets[a] & curator.raw_patient_sets[b])
        overlaps.append({"collection_a": a, "collection_b": b, "shared_tcga_patients": len(shared)})
    save_csv(
        temporary / "task_summary.csv",
        [
            {**row, "group_kinds": json.dumps(row["group_kinds"], sort_keys=True)}
            for row in summaries
        ],
    )
    save_csv(temporary / "centre_summary.csv", centre_rows)
    save_csv(temporary / "split_summary.csv", split_rows)
    save_csv(temporary / "excluded_groups.csv", exclusions)
    save_csv(temporary / "overlap_before.csv", overlaps)
    save_json(temporary / "config.json", config)
    save_json(temporary / "metadata_sources.json", metadata["sources"])
    (temporary / "report.md").write_text(
        report_text(summaries, centre_rows, split_rows, manifest, exclusions)
    )
    for path in sorted(temporary.rglob("*")):
        if path.is_file():
            manifest["files"][str(path.relative_to(temporary))] = file_hash(path)
    save_json(temporary / "manifest.json", manifest)
    if output.exists():
        raise FileExistsError(output)
    os.replace(temporary, output)
    verify_bundle(output)
    print(f"Prepared benchmark: {output}", flush=True)
    print(f"Report: {output / 'report.md'}", flush=True)
    return output


def prepare(config_path):
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    root = (config_path.parent / config["root"]).resolve()
    with stage_lock(root / config["output"], "prepare"):
        return _prepare(config_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "verify"])
    parser.add_argument(
        "--config", type=Path, default=REPO / "configs/experiments/patch_benchmark.yaml"
    )
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.config)
    else:
        if args.bundle is None:
            parser.error("verify requires --bundle")
        manifest = verify_bundle(args.bundle)
        print(f"Verified {len(manifest['files'])} prepared artifacts in {args.bundle}")


if __name__ == "__main__":
    main()

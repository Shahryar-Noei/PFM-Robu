"""Patient identity, overlap exclusion, split coverage and label-isolation checks."""

import csv
import json

import numpy as np
import pytest

from experiments.benchmark_data import (
    PARTITIONS,
    Curator,
    physical_group,
    primary_histology,
    sample,
    source_cv,
    validate_between_tasks,
    validate_plan,
    verify_bundle,
    write_task,
)
from experiments.metric_prediction.data import Cohort


def diagnosis(name, classification="primary", organ="Breast, NOS"):
    return {
        "primary_diagnosis": name,
        "classification_of_tumor": classification,
        "tissue_or_organ_of_origin": organ,
    }


def test_camelyon_nodes_share_patient_but_anonymous_slides_are_not_invented_patients():
    first = physical_group("camelyon", "patient_017_node_2")
    second = physical_group("camelyon", "patient_017_node_4")
    assert first == second
    assert first[1] == "camelyon17_patient"
    assert physical_group("camelyon", "normal_017")[1:] == ("slide", "")
    assert physical_group("camelyon", "normal_017")[0] != first[0]
    assert physical_group("tcga", "TCGA-AA-0001-01Z-00-DX1")[0] == "TCGA-AA-0001"


def test_primary_histology_excludes_mixed_unknown_and_secondary_diagnoses():
    mapping = {"ductal": "IDC", "lobular": "ILC"}
    assert primary_histology([diagnosis("ductal")], mapping, "Breast, NOS") == "IDC"
    assert (
        primary_histology(
            [diagnosis("ductal"), diagnosis("lobular", classification="metastasis")], mapping
        )
        == "IDC"
    )
    assert primary_histology([diagnosis("ductal"), diagnosis("lobular")], mapping) == ""
    assert primary_histology([diagnosis("ductal"), diagnosis("unknown")], mapping) == ""
    assert primary_histology([diagnosis("ductal", organ="Lung")], mapping, "Breast, NOS") == ""


def test_overlap_exclusion_removes_every_class_of_the_patient(tmp_path):
    rows = []
    for centre in ("a", "b", "c"):
        for label in ("normal", "tumor"):
            path = tmp_path / f"{centre}_{label}.png"
            path.touch()
            rows.append(
                sample(path.name, path.name, path.stem, centre, path.stem, "source_case", label)
            )
    for label in ("normal", "tumor"):
        rows.append(
            sample(
                "not-required.png",
                label,
                "TCGA-AA-0001-01Z",
                "a",
                "TCGA-AA-0001",
                "tcga_patient",
                label,
                "TCGA-AA-0001",
            )
        )
    curator = Curator(tmp_path, {"minimum_groups_per_class": 1, "minimum_patches_per_class": 1}, {})
    curator.reserved = {"pathorob_archive": {"TCGA-AA-0001"}}
    curator.candidates = lambda _name, _spec: rows
    retained = curator.select(
        "kidney",
        {
            "adapter": "ccrcc",
            "classes": ["normal", "tumor"],
            "centres": ["a", "b", "c"],
            "exclude_tcga": ["pathorob_archive"],
        },
    )
    assert len(retained) == 6
    assert all(row["patient_id"] != "TCGA-AA-0001" for row in retained)
    assert sum(curator.exclusions.values()) == 2


def test_cross_task_patient_reuse_is_rejected():
    tasks = {"first": [{"group": "TCGA-AA-0001"}], "second": [{"group": "TCGA-AA-0001"}]}
    with pytest.raises(ValueError, match="Cross-task physical-group overlap"):
        validate_between_tasks(tasks)


def test_plan_rejects_patient_leakage_even_when_patch_rows_are_disjoint():
    plan = {name: np.array([2 * i, 2 * i + 1]) for i, name in enumerate(PARTITIONS)}
    plan.update(target="target", validation="validation")
    centres = np.array(["source"] * 6 + ["validation"] * 4 + ["target"] * 2)
    groups = np.array([f"patient{i}" for i in range(12)])
    labels = np.array([0, 1] * 6)
    validate_plan(plan, centres, groups, labels, 2)
    groups[4] = groups[0]
    with pytest.raises(ValueError, match="Physical group/patient leakage"):
        validate_plan(plan, centres, groups, labels, 2)


def test_source_cv_preserves_all_classes_and_physical_groups():
    labels = np.array([0, 1] * 12)
    groups = np.repeat(np.array([f"case{i}" for i in range(12)]), 2)
    train = np.arange(24)
    folds = source_cv(labels, groups, train, 2, 0)
    assert len(folds) == 3
    for a, b in folds:
        assert not (set(groups[a]) & set(groups[b]))
        assert set(labels[a]) == set(labels[b]) == {0, 1}


def test_written_splits_load_with_existing_label_isolation_interface(tmp_path):
    rows = []
    for centre in ("a", "b", "c"):
        for case in range(12):
            for label in ("normal", "tumor"):
                key = f"{centre}/{case}/{label}"
                rows.append(
                    sample(
                        key + ".png",
                        key,
                        str(case),
                        centre,
                        f"{centre}/{case}",
                        "source_case",
                        label,
                    )
                )
    spec = {"classes": ["normal", "tumor"], "centres": ["a", "b", "c"]}
    settings = {"seeds": [0], "source_cv_folds": 3, "source_cv_minimum_folds": 2}
    folder = tmp_path / "prepared/demo"
    plans, exact_counts = write_task(folder, "demo", spec, rows, settings)
    assert len(plans) == 6
    assert len(exact_counts) == 36
    with (folder / "rows.csv").open() as handle:
        reader = csv.DictReader(handle)
        assert "label" not in reader.fieldnames
    cohort = Cohort(tmp_path, "demo", {"cohorts": {"demo": spec}})
    plan = plans[0]
    split = cohort.split(plan)
    allowed = np.concatenate(
        [
            split["train"],
            split["reference"],
            split["validation_geometry"],
            split["validation_outcome"],
        ]
    )
    labels = cohort.label_values(allowed, forbidden_centres=[plan["target"]])
    assert (labels[split["target_test"]] == -1).all()
    with pytest.raises(PermissionError):
        cohort.label_values(split["target_test"], forbidden_centres=[plan["target"]])


def test_sealed_bundle_rejects_modified_artifact(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("original")
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"rows.csv": "wrong"}}))
    with pytest.raises(ValueError, match="Prepared artifact modified"):
        verify_bundle(tmp_path)

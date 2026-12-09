#!/usr/bin/env python3
"""Export the complete fixed B44 annotation resource from a processed panel.

The resource contains per-ALT annotations and fixed training normalization,
without RNA, individual genotypes, sequence representations or model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from geneperc.features import allele_annotations, aggregate_regulatory


ARRAYS = ("variant_keys", "allele_annotations", "chrom_features", "chrom_available",
          "eagle_ref", "eagle_available", "promoter_weight", "enhancer_weight",
          "train_dosage_mean")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def export(panel, output, archive=None):
    panel, output = Path(panel), Path(output)
    metadata = json.loads((panel / "metadata.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    (output / "genes").mkdir(exist_ok=True)
    rms = np.asarray(metadata["train_rms"], dtype=np.float64)
    if rms.shape != (44,) or not np.isfinite(rms).all() or (rms <= 0).any():
        raise ValueError("Expected the 44 fixed training RMS values")
    if len(metadata["regulatory_feature_names"]) != 44:
        raise ValueError("Expected exactly 44 annotation channels")
    files, count, missing_chrom, missing_eagle = [], 0, 0, 0
    phi_error, aggregate_error, exact_phi_genes = 0., 0., 0
    selected_people = sorted(set([0, len(metadata["sample_ids"]) - 1] +
        [metadata["sample_ids"].index(ids[index])
         for ids in metadata["individual_splits"].values() for index in (0, -1)]))
    for number, gene in enumerate(metadata["gene_ids"], 1):
        with np.load(panel / metadata.get("gene_directory", "genes") / f"{gene}.npz",
                     allow_pickle=False) as source:
            values = {key: source[key].copy() for key in ARRAYS}
            phi = allele_annotations(values["chrom_features"], values["eagle_ref"],
                                     values["chrom_available"], values["eagle_available"],
                                     values["promoter_weight"], values["enhancer_weight"])
            expected = values["allele_annotations"]
            if phi.shape != (len(values["variant_keys"]), 44):
                raise ValueError(f"Annotation dimensions differ for {gene}")
            error = float(np.max(np.abs(phi - expected), initial=0))
            phi_error = max(phi_error, error)
            exact_phi_genes += int(np.array_equal(phi, expected))
            if not np.array_equal(phi, expected):
                raise ValueError(f"Per-ALT44 reconstruction differs for {gene}: {error}")
            dose = source["dosage"][selected_people]
            reconstructed = aggregate_regulatory(dose, phi, values["train_dosage_mean"], rms)
            target = source["regulatory_scaled"][selected_people]
            np.testing.assert_allclose(reconstructed, target, atol=4e-6, rtol=3e-6)
            aggregate_error = max(aggregate_error,
                                  float(np.max(np.abs(reconstructed - target), initial=0)))
            values["chrom6"] = phi[:, :6].copy()
            values["interaction_available"] = values["chrom_available"] & values["eagle_available"]
            path = output / "genes" / f"{gene}.npz"
            np.savez_compressed(path, **values)
        count += len(values["variant_keys"])
        missing_chrom += int((~values["chrom_available"]).sum())
        missing_eagle += int((~values["eagle_available"]).sum())
        files.append({"gene_id": gene, "path": f"genes/{gene}.npz", "sha256": digest(path),
                      "bytes": path.stat().st_size, "variant_rows": len(values["variant_keys"])})
        if number % 200 == 0:
            print(f"B44 export and verification: {number}/{len(metadata['gene_ids'])}", flush=True)
    result = {"schema_version": 1, "resource": "complete_fixed_B44_annotations",
        "reference_assembly": metadata["reference_assembly"],
        "gene_ids": metadata["gene_ids"], "gene_variant_rows": count,
        "variant_semantics": "One row per concrete ALT in each gene catalog; an ALT can occur in multiple gene catalogs",
        "alignment_key": "variant_keys", "feature_names": metadata["regulatory_feature_names"],
        "blocks": [{"name": "Chrom6", "columns": [0, 6]},
                   {"name": "REF5_x_Chrom6", "columns": [6, 36]},
                   {"name": "linked8", "columns": [36, 44]}],
        "train_rms": rms.tolist(), "centering_scope": metadata["centering_scope"],
        "scaling_scope": metadata["scaling_scope"],
        "availability": {"missing_chrom_rows": missing_chrom, "missing_eagle_rows": missing_eagle},
        "missing_policy": "Chrom6 and linked8 are zero without ChromBPNet; context30 is zero unless both sources are available",
        "contains_expression_labels": False, "contains_individual_genotypes": False,
        "contains_model_code_or_weights": False, "contains_eagle_alt_predictions": False,
        "public_publication_status": "prepared", "public_url": None,
        "distribution_scope": "prepared_resource",
        "verification": {"gene_count": len(files), "exact_per_alt44_gene_count": exact_phi_genes,
                         "per_alt44_max_abs_error": phi_error,
                         "aggregation_checked_individual_indices": selected_people,
                         "aggregated_scaled_max_abs_error": aggregate_error,
                         "aggregated_scaled_atol": 4e-6, "aggregated_scaled_rtol": 3e-6},
        "files": files}
    (output / "metadata.json").write_text(json.dumps(result, indent=2) + "\n")
    if archive is not None:
        archive = Path(archive)
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "w:gz", compresslevel=6) as destination:
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    info = destination.gettarinfo(str(path), arcname=str(Path(output.name) / path.relative_to(output)))
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    with path.open("rb") as stream:
                        destination.addfile(info, stream)
        print(json.dumps({"archive": archive.name, "bytes": archive.stat().st_size,
                          "sha256": digest(archive), "verification": result["verification"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    export(args.panel, args.output, args.archive)


if __name__ == "__main__":
    main()

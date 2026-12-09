# GenePERC

GenePERC predicts personal gene expression with a gene-conditioned model and
regulatory residual correction.

## Installation

Use Python 3.10 or later. Run commands from the repository root.

```bash
python -m pip install -e '.[plots]'
```

## Data and prediction

Precomputed inputs, Enformer-FT weights and fixed EAGLE/B44 annotations are
available in the [release resources](https://github.com/Y-bit8/GenePERC/releases/tag/V1).
Download the prepared GEUVADIS panel for training:

```bash
python scripts/prepare_assets.py --download --extract --resource geuvadis_processed
```

The included CPU example predicts one gene in 47 individuals:

```bash
python -m geneperc predict --checkpoint models/geneperc.pt \
  --input examples/example_input.npz \
  --output runs/example_prediction.npz
```

GenePERC averages heads trained with seeds 41, 42 and 43, sharing frozen
Enformer-FT seed-42 representations.

## Training

Train GenePERC from the prepared features and fit its regulatory correction:

```bash
python -m geneperc train-base --panel release_assets/data/geuvadis \
  --output-dir runs/base --seeds 41 42 43 --device cuda
python -m geneperc fit-correction --panel release_assets/data/geuvadis \
  --recompute-base --model-dir runs/base --output runs/base/regulatory_coefficients.npz
```

For Enformer-FT, prepare gene-oriented hg19 diploid sequences as
`genes/<gene_id>.npy`, with shape `[N,2,196614]` including three flanking bases
per end; encode A/C/G/T/N as 0/1/2/3/4. Label NPZs contain `target`, `gene_ids`
and `sample_ids`. Training targets are per-gene z scores; validation targets
are corrected log expression. Replace IDs and paths in the
[sequence manifest template](examples/enformer_ft_sequence_manifest.json).

```bash
python -m pip install -e '.[enformer-training]'
python scripts/train_enformer_ft.py --manifest /path/to/sequence_panel/manifest.json \
  --pretrained-model EleutherAI/enformer-official-rough \
  --output-dir runs/enformer_ft --devices 4
```

## Baseline comparisons

The adapters in `baselines/` reproduce the GEUVADIS comparison. Use Python 3.10
and install their additional dependencies:

```bash
python -m pip install -e '.[baselines]'
python baselines/prepare_data.py --fasta /path/to/hg19.fa \
  --vcf-pattern '/path/to/chr{chrom}.vcf.gz' --output-dir runs/baseline_data
```

Supply an indexed hg19 FASTA and the indexed GEUVADIS genotype VCFs
([E-GEUV-1](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-GEUV-1)),
with chromosome names `chr1` in the FASTA and `1` in each VCF.
The corrected expression labels, fixed partitions, gene coordinates and
R-SAGE reference-training targets are included in `baselines/data/`.

Train the comparison models with the included configurations:

```bash
python baselines/sage.py train --method rsage --manifest runs/baseline_data/manifest.json \
  --output-dir runs/sage --seeds 41 42 43 --devices 4
python baselines/sage.py train --method psage --manifest runs/baseline_data/manifest.json \
  --output-dir runs/sage --rsage-dir runs/sage --seeds 41 42 43 --devices 4
python baselines/variformer.py train --manifest runs/baseline_data/manifest.json \
  --output-dir runs/variformer --seeds 41 42 43 --devices 4
python baselines/xdecoder.py train --manifest runs/baseline_data/manifest.json \
  --output-dir runs/xdecoder --seeds 41 42 43 --devices 4
```

Each P-SAGE member starts from its same-seed R-SAGE model. xDecoder trains a
reference decoder before personal-genome training and uses DNA alone for
prediction. Model selection uses validation genes and individuals.

Run `predict` for each selected checkpoint; the default scope is test genes
and test individuals:

```bash
python baselines/sage.py predict --method psage --manifest runs/baseline_data/manifest.json \
  --checkpoint runs/sage/psage/seed41/checkpoints/best.ckpt --output runs/psage41.npz
python baselines/variformer.py predict --manifest runs/baseline_data/manifest.json \
  --checkpoint /path/from/selected_model.json --output runs/variformer41.npz
python baselines/xdecoder.py predict --manifest runs/baseline_data/manifest.json \
  --checkpoint runs/xdecoder/seed41/individual/model.pt --output runs/xdecoder41.npz
python baselines/ensemble.py --inputs runs/psage41.npz runs/psage42.npz runs/psage43.npz \
  --output runs/psage_ensemble.npz
```

Use `--method rsage` for R-SAGE prediction. Repeat prediction for seeds 42
and 43 and average each method's three prediction arrays with `ensemble.py`;
it aligns gene and individual IDs before computing gene-wise correlations.

For the fixed pretrained Enformer baseline, install the TensorFlow extra
and run its CAGE readout:

```bash
python -m pip install -e '.[baselines,enformer-baseline]'
python baselines/enformer.py --manifest runs/baseline_data/manifest.json \
  --output runs/enformer_test.npz
```

Pretrained backbones are fetched from their original public model hosts;
`--model` accepts a local TensorFlow SavedModel for Enformer. Baseline adapters
use the settings in `baselines/configs/`. Upstream source revisions and
SAGEnet/xDecoder license notices are in `baselines/sources.json` and
`baselines/licenses/`.

## Paper figures and results

```bash
python scripts/plot_results.py
```

This reads the saved figure data and writes Figures 1–5 as PDFs to
`runs/paper_results/figures/`. Install Times New Roman or pass
`--font-dir /path/to/fonts`. Predictions and paper result tables are in
`results/`; figure source data and approved PDFs are in `paper/`.

To recompute the cross-cohort correction gains and sensitivity analyses in
Figure 4 from the included predictions:

```bash
python scripts/analyze_cross_cohort.py
```

To rerun the three matched annotation-permutation controls in Figure 3F,
download the GEUVADIS panel as above, then run:

```bash
python scripts/run_matched_permutations.py
```

This reconstructs the permuted regulatory features and refits the correction
on training data for 20 fixed mappings per control, using the saved
GenePERC-base predictions. Analysis outputs are written to
`runs/cross_cohort/` and `runs/matched_permutations/`, respectively.

- GenePERC achieved the highest median gene-wise Pearson correlation among the
  seven models compared in 118 GEUVADIS test genes and 47 test individuals.
- Regulatory correction gains were positively correlated between GEUVADIS and
  638 independent MAGE donors across 116 shared genes.

## License

GenePERC code is released under the [MIT License](LICENSE).
Third-party resources retain their original terms. EAGLE is provided as five
fixed reference-sequence regulatory-element scores.

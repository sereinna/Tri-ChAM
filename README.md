# Tri-ChAM

Core training and evaluation code for cyclic-peptide chameleonicity prediction. The model combines a molecular graph, modified-residue tokens, frozen ESM residue embeddings, and molecular descriptors with Morgan and RDKit path fingerprints. Two encoders contribute representations to a shared classifier. Residue-level chemical conditioning and atom–residue exchange are retained.

Both independent encoders process the same molecule. Query attention combines their corresponding graph, modified-sequence, ESM and chemistry representations into four vectors, which are concatenated for classification. The chemistry branch includes both fingerprints as well as descriptors; the fingerprints are not additional branches. This is the architecture represented in Figure 1b. The implementation retains the earlier dual-fingerprint model, without the later training variant's fusion-branch dropout.

This is the dual-fingerprint model associated with the following **Dynamic, identity-grouped random** result:

| ROC-AUC | PR-AUC (AP) | MCC | Balanced accuracy | F1 | Precision |
| --- | --- | --- | --- | --- | --- |
| 0.615440 ± 0.022902 | 0.283757 ± 0.011395 | 0.130594 ± 0.024228 | 0.576180 ± 0.012043 | 0.368619 ± 0.008194 | 0.271847 ± 0.030755 |

The reference row is an exploratory summary of three runs selected using test results; ± denotes sample standard deviation. It is not a single-checkpoint score. This package contains one model implementation and one fixed data partition for a compact train/test workflow. It does not reproduce the original multi-run summary in one invocation. Historical trained weights are not included; `train.py` creates a checkpoint for `test.py`.

## Contents

```text
TriChAM/
├── README.md
├── train.py                 Training command
├── test.py                  Evaluation and prediction command
├── data/
│   ├── dynamic.csv          Final Dynamic cohort
│   ├── static.csv           Final Static reference cohort
│   └── monomers.csv         Monomer chemistry, token identifiers and ESM mapping
├── env/
│   └── requirements.txt     Python dependencies
├── src/
│   ├── __init__.py
│   ├── data.py              Table validation, data paths and vocabulary
│   ├── chemistry.py         Monomer chemistry and atom–residue correspondence
│   ├── features.py          Graph, ESM, fingerprints and numerical preprocessing
│   ├── model.py             Final Tri-ChAM architecture
│   ├── metrics.py           Classification metrics and threshold selection
│   ├── training.py          Classifier fitting and checkpoint creation
│   └── inference.py         Reusable frozen predictor and test evaluation
└── guided/
    ├── __init__.py
    └── objective.py         Tri-ChAM reward and sequence-loss integration
```

The top-level commands handle command-line arguments and outputs; their implementations live in `src/`. Training, evaluation and generation scoring share the same feature definitions. `Predictor` keeps the frozen classifier and ESM model loaded across candidate batches. `guided/` contains only the small reward/loss interface needed by an external generator, and `env/` contains the dependency specification rather than a bundled virtual environment. All documentation is in this file.

Dynamic contains 4,668 molecules with 998 positive labels; Static contains 2,171 molecules with 99 positive labels. The tables contain only included molecules and their final labels. They remain separate datasets. The default model workflow uses Dynamic.

The columns are `uid`, `smiles`, `sequence_json`, `label`, `confidence`, `source`, and `split`. `sequence_json` is a JSON list of monomer names. `split` is `train`, `validation`, or `test`; the provided assignments preserve molecular identity separation. Monomer chemistry originates from the CycPeptMPDB monomer resource.

## Install and run

Use Python 3.10 or later. Install PyTorch for the intended CPU or CUDA environment, then install the dependencies from the repository root:

```bash
python -m pip install -r env/requirements.txt
```

The CPU checks used Python 3.13, PyTorch 2.9.1, PyG 2.7.0, fair-esm 2.0.0, RDKit 2026.03.4, NumPy 2.5.4, pandas 3.0.3 and scikit-learn 1.8.0.

Run from this directory:

```bash
python train.py --data data/dynamic.csv --output model.pt
python test.py --data data/dynamic.csv --checkpoint model.pt --output predictions.csv
```

Use `--device cpu` to run on a CPU. Both commands accept `--esm <ESM-model-file.pt>` for an existing local ESM-2 model. Otherwise, [fair-esm](https://github.com/facebookresearch/esm) downloads its standard ESM-2 model on first use; that initial download needs internet access. The ESM model remains frozen.

Training uses only `train` rows to fit descriptor imputation, standardization and piecewise numerical embeddings. Validation selects the training checkpoint and classification threshold. Test rows do not enter training or selection. The saved checkpoint contains the parameters and preprocessing state needed for testing. No separate configuration file is required.

For new molecules, supply a CSV with `smiles` and `sequence_json`, optionally `uid` and `label`, without a `split` column. `test.py` writes probabilities and binary predictions. When a `split` column exists, it evaluates only `test` rows. When labels exist, it prints the six metrics above. The model uses molecular connectivity and chemistry; PDB coordinates are not required. Preserve the supplied residue ordering. Unknown monomers use the unknown token and ESM `X`; predictions on such inputs need separate validation.

## Updating a generator with Tri-ChAM

BoltzGen generates cyclic backbones, BoltzIF samples sequences, and the frozen Tri-ChAM classifier supplies the only external reward. Train the classifier with this package, freeze the resulting checkpoint, and use the `probability` returned by `test.py` for each candidate:

```text
reward = P_Tri-ChAM(label = 1)
weights = existing_backbone_wise_RWR_transform(reward)
loss = sum(weights * sequence_NLL) / sum(weights) + existing_parameter_anchor
```

For repeated scoring inside an existing Python generation runner, reuse `src.inference.Predictor`. Its `predict` method accepts a molecule DataFrame with `smiles` and `sequence_json` and scores every supplied row. The file-based `test.py` command separately handles test-split selection. The following fragment shows how the included helpers connect to the external BoltzIF runner:

```python
from src.inference import Predictor
from guided.objective import tricham_reward, sequence_loss, anchor_penalty

# Create once before the generation rounds.
predictor = Predictor("model.pt", device="cuda")
initial_parameters = {
    name: parameter.detach().clone() for name, parameter in decoder.named_parameters()
}

# Repeat for a candidate batch supplied by the external runner.
predictions = predictor.predict(candidates)
reward = tricham_reward(predictions["probability"].to_numpy())
weights = existing_backbone_wise_RWR_transform(reward)
loss = sequence_loss(logits, targets, valid_mask & design_mask, weights)
loss = loss + anchor_strength * anchor_penalty(decoder, initial_parameters)
```

This is an integration fragment, not a standalone generation command: the external runner supplies the decoder, candidate table, logits, targets, masks, weighting transform and optimizer. Preserve candidate order between scoring, weighting and sequence loss. `tricham_reward` validates probabilities and detaches them from gradients. `sequence_loss` uses uniform weights when its `weights` argument is omitted. Save the initial decoder parameters once, before any updates. The scorer and backbone/sequence encoders remain frozen; the external runner is responsible for restricting its optimizer to the decoder.

`sequence_NLL` is the mean cross-entropy over the designed, valid residues, calculated from the BoltzIF decoder logits and sampled sequence. The existing reward-to-weight transformation and decoder parameter anchoring are retained. For the control, use uniform sample weights with the same decoder-update budget. For the guided arm, derive those weights only from the Tri-ChAM probability. Both arms start from the same original BoltzIF checkpoint.

In equations, for sequence $x_i$ on backbone $b_i$,

$$R_i=P_{\phi}(\mathrm{label}=1\mid x_i),\qquad w_i=\mathcal{T}_{b_i}(R_i),$$

$$\ell_i(\theta)=-\frac{1}{|\mathcal{M}_i|}\sum_{j\in\mathcal{M}_i}\log\pi_{\theta}(x_{ij}\mid b_i,\widetilde{x}_i),$$

$$\mathcal{L}(\theta)=\frac{\sum_i w_i\ell_i(\theta)}{\sum_i w_i}+\frac{\eta}{|\theta|}\|\theta-\theta_0\|_2^2.$$

Here, $\mathcal{M}_i$ contains valid design positions, $\widetilde{x}_i$ is the masked sequence input, and $\theta_0$ is the initial decoder. The existing backbone-wise transform $\mathcal{T}$ centers the probabilities by the middle sorted value, scales them by their root-mean-square deviation, then applies exponential weighting, clipping, uniform mixing and mean-one normalization. Its numerical controls remain those of the external RWR implementation. The anchoring term regularizes decoder parameters; it is not a molecular-property score. The control uses $w_i=1$.

Repeat sampling, Tri-ChAM scoring and decoder updates within each training round. Update only the sequence decoder; the backbone generator and Tri-ChAM scorer remain frozen. Computing probabilities only after final sampling does not update the generator. BoltzIF contributes its existing sequence likelihood to the loss; there is no additional standalone BoltzGen quality-score term. No permeability, solubility or soft support score enters the reward. Input validity and exact monomer compatibility checks remain preprocessing requirements.

This package supplies the Tri-ChAM implementation, lightweight reward/loss helpers and update instructions. BoltzGen, BoltzIF and their generation runner are external dependencies and are not bundled. The previously completed generation and MD experiments used a different reward and a separately trained scorer checkpoint; they do not validate this revised protocol with the packaged classifier. No full generation or MD rerun is included.

## MD settings

The validation simulations used GROMACS with the CHARMM36m peptide force field from the CHARMM36 force-field distribution. Water used explicit TIP3P with 0.15 M NaCl and neutralizing ions. The nonpolar solvent was explicit n-hexane with CHARMM HEXA parameters and neutralizing counterions as needed. Fixed protonation states assigned for aqueous pH 7.4 were retained in both solvents. Simulations used 300 K, a 2 fs time step, LINCS constraints, PME electrostatics, and a 1.2 nm nonbonded cutoff with van der Waals switching from 1.0 to 1.2 nm. Temperature and pressure coupling used V-rescale and C-rescale, respectively. Each solvent production trajectory was 100 ns, with one replicate.

Membrane umbrella sampling used a 128-lipid POPC bilayer, 28 windows spanning 0–4 nm along the membrane normal, a harmonic force constant of 1,000 kJ mol⁻¹ nm⁻², and 1 ns equilibration plus 20 ns production per window, with one replicate. PMFs were reconstructed with WHAM. These settings describe the performed protocol; a PMF is not a permeability coefficient.

## Verification

The compact implementation was compared with the original model used for the reference row under identical parameter tensors and real molecular/ESM inputs. State-dictionary loading, predictions, intermediate representations and training gradients matched. A small real-data training run, checkpoint reload and held-out test run passed on CPU. These are code checks, not a new full-dataset reproduction of the reference metrics. No verification weights or temporary outputs are distributed.

After organizing the code into packages, the model architecture, training equations and final data were checked against the preceding implementation. Existing checkpoints retained their predictions, and a fresh archive extraction passed a real-data train/reload/test cycle from an unrelated working directory. Repeated `Predictor` calls reused the same frozen models. The guidance helpers passed analytical loss, masked-gradient, detached-weight and parameter-anchor checks.

An integration check using the pre-existing experiment's frozen scorer and BoltzIF checkpoint reproduced three saved probabilities within 2.4e-7, confirmed that obsolete property scores cannot affect the new sample weights, and completed one real CPU optimizer step that changed only decoder parameters. This checks the update mechanism; it does not establish generation outcomes for a classifier trained from this package.

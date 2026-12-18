# Excluded model files and size checks

The cutoff is 45,000,000 bytes per file, measured before Git compression. No individual file in the project exceeded that cutoff. All research logs, predictions, split files and audit tables fit. The archive and weight extensions are excluded at every size. The largest archive is below the cutoff.

## Downloaded adapters

All eight files have a .tgz suffix but use Zstandard compression. SHA-256 and sizes were checked against the [initial records](../data/trained_models.json) and [Phase B records](../data/upgrade_v2/trained_models_phase_b.json). The initial noisy adapter is named ade-baseline. The four earlier [audit entries](../data/kaggle_four/local_audit.json) and [Phase B checks](../data/upgrade_v2/phase_b_checkpoint_audit.json) identify both archive and extracted weights. These are content hashes, distinct from the FP16 inference fingerprints.

| Local relative path | Bytes | SHA-256 |
|---|---:|---|
| `data/checkpoints/ade-baseline.tgz` | 43877914 | `8ddb2e409861c74411d4e8626b52f7812810bae7b847f81fdccf1083102fad37` |
| `data/checkpoints/ade-clean.tgz` | 44195753 | `07a8f5d660969ec2cee41554034d8421868b56f6dd628007a39c9ebc1d63bede` |
| `data/checkpoints/ade-random-control.tgz` | 43855854 | `c59daa11f81b1d3b1abc637464f4f28d4789b5811ee99c6c00a68596e5ad3ffb` |
| `data/checkpoints/ade-verified.tgz` | 44255655 | `686b8546e701cdee41e7d5c4162e00899b1b0da84bab2a74557ff5935bda8208` |
| `data/upgrade_v2/checkpoints_phase_b/asymmetric_fn_cleanlab.tgz` | 44142504 | `a09fc770a9616fa56900f06e4e8f1dcf79ef56f9ec8a4cc52dde556fb6b78d50` |
| `data/upgrade_v2/checkpoints_phase_b/asymmetric_fn_noisy.tgz` | 43997807 | `f9a7a1b216c892833526471215348a4b34504548ecee0cb4929c28e928b3623b` |
| `data/upgrade_v2/checkpoints_phase_b/cleanlab_verified.tgz` | 44206950 | `ba3fdcdd11da9030914d33b56349755ba2db475c86ef0c26377177bee9692611` |
| `data/upgrade_v2/checkpoints_phase_b/prior_matched_noisy.tgz` | 43810472 | `aaaab35b84fd0309d0d752274069c37a2a9cbc00e1763c728ac4d6b5416c13e8` |

## Extracted weights

Every archive member matched the corresponding extracted file. Header, shape, contiguous offsets and finite-value checks found 192 F32 LoRA tensors in each adapter. All eight weight digests differ.

| Local relative path | Bytes | SHA-256 |
|---|---:|---|
| `data/checkpoints/ade-baseline/adapter_model.safetensors` | 43675104 | `55eede37a7d2b839f3b38314ffd62365ed4372db035c3b7092b38ba2591753cf` |
| `data/checkpoints/ade-clean/adapter_model.safetensors` | 43675104 | `c620bf943c396a02d42ad988e090c1aadfb1c3fca49739037a4c55687db8acaa` |
| `data/checkpoints/ade-random-control/adapter_model.safetensors` | 43675104 | `f6e6fc84677e9dc331efe677b6b102769c50e4b4106e13ecdf4b4c030b40c0a4` |
| `data/checkpoints/ade-verified/adapter_model.safetensors` | 43675104 | `3851f53ec24ec1140d90f84936e0ba9e8245d1c44f390daf2a65b30198cf43b0` |
| `data/upgrade_v2/checkpoints_phase_b/asymmetric_fn_cleanlab/adapter_model.safetensors` | 43675104 | `cb4cf263ace5aa8b246836ff6d7f91289534e29558960f6d1aaac8465f88a0dd` |
| `data/upgrade_v2/checkpoints_phase_b/asymmetric_fn_noisy/adapter_model.safetensors` | 43675104 | `f056bff46c7c8f7eb4c308d29c78c00376844d1174e56468efe76a23fbf54c1b` |
| `data/upgrade_v2/checkpoints_phase_b/cleanlab_verified/adapter_model.safetensors` | 43675104 | `8a89ff4a8f33486ae09064d90a4a888bcdef9f11d58a38032e3d3eb66e956210` |
| `data/upgrade_v2/checkpoints_phase_b/prior_matched_noisy/adapter_model.safetensors` | 43675104 | `dd68a387c09c72ddad8049676f4b3cf85a370b06005f91439f278264fc9f8c25` |

### Duplicate staging copies

These four files match the corresponding Phase B weights.

| Local relative path | Bytes | SHA-256 |
|---|---:|---|
| `data/upgrade_v2/staging_phase_b/dataset/asymmetric_fn_cleanlab--adapter_model.safetensors` | 43675104 | `cb4cf263ace5aa8b246836ff6d7f91289534e29558960f6d1aaac8465f88a0dd` |
| `data/upgrade_v2/staging_phase_b/dataset/asymmetric_fn_noisy--adapter_model.safetensors` | 43675104 | `f056bff46c7c8f7eb4c308d29c78c00376844d1174e56468efe76a23fbf54c1b` |
| `data/upgrade_v2/staging_phase_b/dataset/cleanlab_verified--adapter_model.safetensors` | 43675104 | `8a89ff4a8f33486ae09064d90a4a888bcdef9f11d58a38032e3d3eb66e956210` |
| `data/upgrade_v2/staging_phase_b/dataset/prior_matched_noisy--adapter_model.safetensors` | 43675104 | `dd68a387c09c72ddad8049676f4b3cf85a370b06005f91439f278264fc9f8c25` |

## Other exclusions

The [ignore rules](../.gitignore) exclude local credentials, environments, installed packages, caches, the run lock, the private contact form and its preview, and the portable submission ZIP. The wildcard for token names also excludes tokenizer.json, tokenizer_config.json and special_tokens_map.json from model and staging directories. Adapter configurations, trainer states and templates are included. The PHEE annotation ZIP is a dataset input and is included.

The [public inventory](ARTIFACTS.tsv) records byte sizes and SHA-256 hashes for the published evidence. Reviewers can check predictions without downloading model weights. Repeating inference requires the original weights and associated tokenizer files.

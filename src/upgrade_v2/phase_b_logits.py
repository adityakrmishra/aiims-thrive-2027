"""Kaggle T4 entrypoint, assembled by phase_b_stage.py with exact Phase A inference code."""


def run_phase_b():
    import torch
    from types import SimpleNamespace

    out = Path('/kaggle/working')
    frame = pd.read_json(TEST_INPUT, lines=True)
    if (hashlib.sha256(TEST_INPUT.read_bytes()).hexdigest() != TEST_SHA256 or
            len(frame) != 3135 or frame.label.value_counts().to_dict() != {0: 2494, 1: 641}):
        raise ValueError('Held-out set differs from v4')
    # The v4 manifest accesses FOUR in four-way mode. Here that global contains
    # the exact new list, even if the number of approved conditions differs.
    settings = SimpleNamespace(base_model=MODEL_ID, batch_size=16, smoke_only=False, four=True)
    report = manifest(settings)
    if any(report[key] != expected for key, expected in PLAN['parity'].items()):
        raise ValueError('Phase A generator parity check failed')
    if not torch.cuda.is_available() or 'T4' not in report['gpu']:
        raise RuntimeError('Expected a Kaggle T4')
    report.update(archive_sha256=PLAN['archives'], phase_a_fingerprints=PLAN['prior'],
                  test_sha256=TEST_SHA256, test_rows=len(frame), external_phee=PLAN['external_phee'],
                  mass_checks={}, outputs={}, cuda_allocated_after_unload={})
    print('PHEE', report['external_phee'], flush=True)
    loaded = report['loaded_adapter_sha256']
    for name in FOUR:
        print('Starting', name, flush=True)
        bundle = load_model_for_inference(CHECKPOINTS[name], MODEL_ID)
        try:
            fingerprint = bundle[0].ade_weight_digest
            if (fingerprint != PLAN['weights'][name] or fingerprint in loaded.values()
                    or fingerprint in PLAN['prior'].values()):
                raise ValueError('Unknown or duplicate FP16 LoRA fingerprint for ' + name)
            loaded[name] = fingerprint
            print(name, 'FP16 adapter SHA-256', fingerprint, flush=True)
            report['mass_checks'][name] = score(
                bundle, frame.text.tolist(), frame.label.tolist(), name, out)
            output = out / (name + '.jsonl')
            report['outputs'][output.name] = hashlib.sha256(output.read_bytes()).hexdigest()
        finally:
            del bundle
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            report['cuda_allocated_after_unload'][name] = torch.cuda.memory_allocated()
            print(name, 'released', report['cuda_allocated_after_unload'][name], flush=True)
    report['finished'] = datetime.now(timezone.utc).isoformat()
    with (out/'manifest.json').open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print('Completed', list(loaded), flush=True)


if __name__ == '__main__':
    FOUR = tuple(PLAN['conditions'])
    ALIASES = {}
    HASHES = PLAN['inputs']
    run_phase_b()

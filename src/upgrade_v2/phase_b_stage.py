"""One private, version-pinned Phase B T4 evaluation.

Use prepare -> upload -> push -> watch -> verify, each with --conditions NAME ...
The first and last steps are offline. Interrupted watching can be resumed without
submitting anything. The lock files deliberately prevent duplicate submissions.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
from stage import DATA, OUT, OWNER, call, log, read, rows, sha, write
from verify_checkpoints import TEST_SHA, WEIGHTS, check_archive, require, tensor_layout

STAGING = OUT/'staging_phase_b'
DATASET = STAGING/'dataset'
KERNEL = STAGING/'kernel'
RESULTS = OUT/'kaggle_phase_b'
CHECKPOINTS_DIR = OUT/'checkpoints_phase_b'
APPROVED = ['prior_matched_noisy', 'cleanlab_verified', 'asymmetric_fn_noisy', 'asymmetric_fn_cleanlab']
ADAPTER = ('adapter_config.json', WEIGHTS)
COMMON = ('config.json', 'tokenizer.json', 'tokenizer_config.json',
          'chat_template.jinja', 'special_tokens_map.json')
TEST = 'held_out_test.jsonl'
PARITY = ('model', 'revision', 'generation', 'prompt_template', 'enable_thinking',
          'batch_size', 'dtype', 'prompt_mode', 'synthetic_only')


def now():
    return datetime.now().astimezone().isoformat()


def fp16_digest(path):
    """Replicate the v4 key + NUL + contiguous little-endian FP16 convention."""
    from safetensors.numpy import load_file
    stored = call(load_file, str(path))
    require(len(stored) == 192, 'Expected 192 LoRA tensors')
    fingerprint = hashlib.sha256()
    for key, weights in sorted(stored.items()):
        values = weights.astype('<f2')
        require(np.isfinite(values).all(), 'Nonfinite half weights in ' + key)
        fingerprint.update(key.encode('utf8') + b'\0')
        fingerprint.update(values.tobytes())
    return fingerprint.hexdigest()


def normalized_config(path):
    cfg = read(path/'adapter_config.json')
    for key in ('exclude_modules', 'target_modules'):
        cfg[key] = sorted(cfg[key])
    return cfg


def reference():
    archive = OUT/'logits_four'/'manifest.json'
    require(sha(archive) == read(OUT/'handoff_checks.json')['jobs']['logits']['files']['manifest.json'],
            'Phase A manifest changed')
    prior = read(archive)
    v4 = read(DATA/'kaggle_four'/'run_manifest.json')
    require(all(prior[k] == v4[k] for k in (*PARITY, 'loaded_adapter_sha256', 'inputs')),
            'Phase A disagrees with v4')
    require(sha(DATA/TEST) == prior['inputs']['verified'][TEST] == TEST_SHA, 'Held-out file mismatch')
    return prior


def make_plan(names, *, compare_archives):
    require(names == APPROVED, 'Condition list or order differs from the approved Phase B request')
    state = read(OUT/'trained_models_phase_b.json')
    require(state['selected_conditions'] == names and set(state['runs']) == set(names),
            'Phase B training state differs from requested conditions')
    prior = reference()
    baseline = DATA/'checkpoints'/'ade-baseline'
    for key, h in prior['inputs']['baseline'].items():
        require(sha(baseline/key) == h, 'Old reference changed ' + key)
    schema = OUT/'external_phee/schema_manifest.json'
    phee = read(schema)
    require(phee['status'] == 'BLOCKED' and phee['overlap_count'] is None,
            'Phase A external set changed. Check parity before evaluation.')
    plan = dict(conditions=names, archives={}, inputs={}, weights={}, test_sha256=TEST_SHA,
                parity={k:prior[k] for k in PARITY}, prior=prior['loaded_adapter_sha256'],
                external_phee=dict(status='BLOCKED', repo=phee['repo'], hub_http=phee['hub_http'],
                                   reason='Phase A did not produce an external test set.',
                                   schema_manifest_sha256=sha(schema)))
    base_layout = tensor_layout(baseline/WEIGHTS)
    for name in names:
        run = state['runs'][name]
        archive = CHECKPOINTS_DIR/(name+'.tgz')
        folder = CHECKPOINTS_DIR/name
        require(run['status'] == 'succeeded' and sha(archive) == run['archive_sha256'],
                name + ' status or archive SHA mismatch')
        if compare_archives:
            check_archive(archive, folder)
        require(normalized_config(folder) == normalized_config(baseline), name+' PEFT config mismatch')
        require(tensor_layout(folder/WEIGHTS) == base_layout, name+' tensor layout mismatch')
        files = {k:sha(folder/k) for k in (*ADAPTER, *COMMON)}
        require(all(files[k] == prior['inputs']['baseline'][k] for k in COMMON),
                name+' base configuration, chat template or tokenizer changed')
        digest = fp16_digest(folder/WEIGHTS)
        require(digest not in plan['weights'].values() and digest not in plan['prior'].values(),
                name+' duplicate FP16 fingerprint')
        plan['archives'][name] = run['archive_sha256']
        plan['inputs'][name] = files
        plan['weights'][name] = digest
    return plan


# Kaggle accepts a flat private dataset. Reconstruct adapter folders in the
# disposable kernel, using one copy of the shared tokenizer and chat template.
MOUNT = """
def input_arguments(phase, hashes, root):
    import shutil
    global CHECKPOINTS, TEST_INPUT
    found = list(root.rglob('held_out_test.jsonl'))
    if len(found) != 1:
        raise RuntimeError('Expected exactly one held-out file')
    TEST_INPUT = found[0]
    if hashlib.sha256(TEST_INPUT.read_bytes()).hexdigest() != PLAN['test_sha256']:
        raise ValueError('Held-out digest mismatch')
    CHECKPOINTS = {}
    for name, files in hashes.items():
        dest = Path('/kaggle/temp/ade-phase-b')/name
        dest.mkdir(parents=True, exist_ok=False)
        for key, digest in files.items():
            src = TEST_INPUT.parent / ((name + '--' + key) if key in ADAPTER else key)
            shutil.copyfile(src, dest/key)
            if hashlib.sha256((dest/key).read_bytes()).hexdigest() != digest:
                raise ValueError('Wrong bytes for '+name+'/'+key)
        CHECKPOINTS[name] = dest
    return ['phase-b']

if __name__ == '__main__':
    prepare_kaggle('phase_b', PLAN['inputs'])
"""


def kernel_source(plan):
    bootstrap = (HERE.parent/'kaggle_bootstrap.py').read_text(encoding='utf8')
    setup = bootstrap[:bootstrap.index('def input_arguments')] + bootstrap[
        bootstrap.index('def prepare_kaggle'):bootstrap.index('if __name__ == "__main__"')]
    # Preserve the exact installed version from the historical logit run.
    setup = setup.replace('accelerate>=1.10,<2', 'accelerate==1.15.0')
    v4 = (HERE.parent/'04_evaluate_kaggle.py').read_text(encoding='utf8').split('def main():')[0]
    score = (HERE/'logits_job.py').read_text(encoding='utf8').split('def run_logits():')[0]
    original = OUT/'staging/logits/kernel/run.py'
    require(sha(original) == read(original.parents[1]/'push_started.json')['sha'],
            'Historical Kaggle source changed')
    prior = original.read_text(encoding='utf8')
    require(v4 in prior and score in prior and bootstrap in prior, 'Phase A source parity failed')
    run = (HERE/'phase_b_logits.py').read_text(encoding='utf8')
    code = '\n'.join([f'PLAN={plan!r}', f'ADAPTER={ADAPTER!r}', setup, MOUNT, v4, score, run])
    compile(code, 'run.py', 'exec')
    return code


def mounts(plan):
    sources = {TEST: (DATA/TEST, TEST_SHA)}
    for name, files in plan['inputs'].items():
        for k, h in files.items():
            filename = name+'--'+k if k in ADAPTER else k
            sources.setdefault(filename, (CHECKPOINTS_DIR/name/k, h))
    return sources


def metadata(plan):
    suffix = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:10]
    slug = 'thrive-ade-phase-b-'+suffix
    ds = dict(id=OWNER+'/'+slug+'-input', title=slug.replace('-',' ').title()+' Input',
              licenses=[{'name':'other'}])
    kernel = dict(id=OWNER+'/'+slug, title=slug.replace('-',' ').title(), code_file='run.py',
                  language='python', kernel_type='script', is_private=True, enable_gpu=True,
                  enable_internet=True, dataset_sources=[ds['id']])
    return ds, kernel


def stage_or_check(plan, prepare=False):
    ds, kernel = metadata(plan)
    code = kernel_source(plan)
    files = mounts(plan)
    if prepare:
        require(not (STAGING/'upload_started.json').exists(), 'Already started an upload')
        for path in (KERNEL, DATASET):
            path.mkdir(parents=True, exist_ok=True)
        for target, (source, _) in files.items():
            if not (DATASET/target).exists():
                shutil.copyfile(source, DATASET/target)
        for file, item in [(DATASET/'dataset-metadata.json',ds),(KERNEL/'kernel-metadata.json',kernel),
                           (STAGING/'plan.json',plan)]:
            if not file.exists():
                write(file,item)
        if not (KERNEL/'run.py').exists():
            with (KERNEL/'run.py').open('x',encoding='utf8',newline='\n') as out:
                out.write(code)
    require(read(STAGING/'plan.json') == plan and read(DATASET/'dataset-metadata.json') == ds
            and read(KERNEL/'kernel-metadata.json') == kernel, 'Staging metadata changed')
    require({p.name for p in DATASET.iterdir()} == {*files,'dataset-metadata.json'}
            and {p.name for p in KERNEL.iterdir()} == {'kernel-metadata.json','run.py'}, 'Unexpected files')
    for filename, (_, expected) in files.items():
        require(sha(DATASET/filename) == expected, 'Changed private payload '+filename)
    require((KERNEL/'run.py').read_bytes() == code.encode('utf8'), 'Source differs from staged file')
    return ds['id'], kernel['id']


def wait_private(api, ref):
    """Check Kaggle status and visibility independently of the create response."""
    for trial in range(24):
        try:
            status = call(api.dataset_status, ref)
        except Exception as e:
            # Transient until publication to this account. Retry only this read.
            if trial >= 4 or getattr(getattr(e, 'response', None), 'status_code', None) != 403:
                raise
            status = 'awaiting owner access'
        if status == 'ready':
            for page in range(1, 6):
                items = call(api.dataset_list, mine=True, page=page)
                if not items:
                    break
                for item in items:
                    if item and item.ref == ref:
                        require(item.is_private, 'Dataset is not private')
                        log('Phase B Kaggle confirmed ready and private '+ref)
                        return
        if status in ('error','failed'):
            raise RuntimeError(f'Kaggle dataset {ref} {status}')
        time.sleep(10)
    raise TimeoutError('Kaggle has not confirmed private readiness for '+ref)


def version_ref(kernel):
    ref = read(STAGING/'version.json')['ref']
    require(ref.rsplit('/',1)[0] == kernel and ref.rsplit('/',1)[1].isdigit(), 'Unexpected submission ID')
    require(read(STAGING/'push_started.json')['sha256'] == sha(KERNEL/'run.py'), 'Changed submission')
    return ref


def verify_remote(ref, ds):
    path = STAGING/'remote'
    info = read(path/'kernel-metadata.json')
    require(info['id'] == ref.rsplit('/',1)[0] and info['is_private'] and info['dataset_sources'] == [ds]
            and info['machine_shape'] == 'NvidiaTeslaT4', 'Unexpected remote private kernel or mounts')
    require((path/info['code_file']).read_text(encoding='utf8') == (KERNEL/'run.py').read_text(encoding='utf8'),
            'Remote script differs from staged script')


def verify_output(folder, plan):
    manifest = read(folder/'manifest.json')
    require(manifest['finished'] and 'T4' in manifest['gpu']
            and all(manifest[k] == v for k,v in plan['parity'].items()), 'Incomplete run or parity error')
    require(manifest['test_sha256'] == TEST_SHA and manifest['test_rows'] == 3135
            and manifest['inputs'] == plan['inputs'] and manifest['archive_sha256'] == plan['archives']
            and manifest['conditions'] == plan['conditions'] and manifest['phase_a_fingerprints'] == plan['prior']
            and manifest['loaded_adapter_sha256'] == plan['weights']
            and manifest['external_phee'] == plan['external_phee'], 'Wrong checkpoint, data or selection')
    require(set(manifest['outputs']) == {name+'.jsonl' for name in plan['conditions']}, 'Condition outputs')
    require(any(p.stat().st_size for p in folder.glob('*.log')), 'Missing kernel log')
    gold = rows(DATA/TEST)
    for name in plan['conditions']:
        path = folder/(name+'.jsonl')
        require(sha(path) == manifest['outputs'][path.name], name+' prediction digest mismatch')
        samples = rows(path)
        require(len(samples) == len(gold) == 3135 and
                all(r['id'] == i and r['gold'] == gold[i]['label'] for i,r in enumerate(samples)), name+' alignment')
        check = manifest['mass_checks'][name]
        require(check['token_ids'] == {'Yes':9175,'No':2665,' Yes':7179,' No':2233}
                and check['mass_min'] == min(s['raw_yes_no_mass'] for s in samples)
                and check['mass_max'] == max(s['raw_yes_no_mass'] for s in samples)
                and 0 < check['mass_min'] <= check['mass_max'] <= 1+1e-12, name+' raw mass')
        require(manifest['cuda_allocated_after_unload'][name] >= 0, name+' cleanup record')


def retrieve(api, ref, plan):
    if RESULTS.exists():
        raise FileExistsError('Phase B outputs already exist. Use verify.')
    with tempfile.TemporaryDirectory(dir=STAGING) as tmp:
        dst = Path(tmp)/'outputs'
        dst.mkdir()
        call(api.kernels_output, ref, path=str(dst), file_pattern=r'\.jsonl?$', quiet=True)
        if not any(p.stat().st_size for p in dst.glob('*.log')):
            (dst/'kaggle.log').write_text(call(api.kernels_logs, ref), encoding='utf8')
        verify_output(dst, plan)
        files = {p.name:sha(p) for p in dst.iterdir()}
        write(dst/'download_receipt.json', dict(ref=ref, retrieved=now(), files=files,
                                                kernel_sha256=sha(KERNEL/'run.py')))
        dst.rename(RESULTS)
    log(f'Phase B downloaded {ref} and verified output hashes and row alignment. Statistical audit pending.')


def monitor(api, action, ref, ds, plan):
    if action == 'stream':
        for event in call(api.kernels_logs_stream, ref):
            line = event.get('data','').strip()
            if ('Decoded' in line or 'FP16 adapter' in line or 'released' in line or
                    line.startswith(('Starting','Validated','Completed','RuntimeError','Traceback','ValueError'))):
                print(line[:400], flush=True)
        return
    if action == 'watch':
        call(api.kernels_pull, ref, path=str(STAGING/'remote'), metadata=True, quiet=True)
        verify_remote(ref, ds)
        log('Phase B checked remote source, private status, T4 and dataset for '+ref)
    previous = None
    while True:
        from requests.exceptions import ConnectionError, Timeout, SSLError
        for attempt in range(5):
            try:
                result = call(api.kernels_status, ref)
                break
            except (ConnectionError, Timeout) as e:
                if attempt == 4 or (isinstance(e, SSLError) and 'UNEXPECTED_EOF' not in str(e)):
                    raise
                log('Phase B status read interrupted, reconnecting to '+ref)
                time.sleep(10*(attempt+1))
        state = str(result.status).split('.')[-1].lower()
        if previous != state:
            log(f"Phase B {ref} {state} {getattr(result,'failure_message','') or ''}")
            previous = state
        if action == 'status':
            return
        if state == 'complete':
            retrieve(api, ref, plan)
            return
        if state not in ('running','queued','pending','starting'):
            error = call(api.kernels_logs, ref)
            (STAGING/'failed.log').write_text(error, encoding='utf8')
            raise RuntimeError(state+' '+error[-2000:])
        time.sleep(35)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','upload','push','watch','stream','status','verify'])
    parser.add_argument('--conditions', nargs='+', required=True, choices=APPROVED)
    args = parser.parse_args()
    action = args.action
    plan = make_plan(args.conditions, compare_archives=action in ('prepare','verify'))
    ds, kernel = stage_or_check(plan, prepare=action == 'prepare')
    if action == 'prepare':
        log(f"Phase B prepared {len(args.conditions)} verified checkpoints {args.conditions}. "
            f"Script SHA-256 {sha(KERNEL/'run.py')}. No submission.")
        return
    if action == 'verify':
        ref = version_ref(kernel)
        verify_remote(ref, ds)
        receipt = read(RESULTS/'download_receipt.json')
        require(receipt['ref'] == ref and receipt['kernel_sha256'] == sha(KERNEL/'run.py')
                and 'manifest.json' in receipt['files']
                and all(sha(RESULTS/p) == h for p,h in receipt['files'].items()), 'Retrieval hash mismatch')
        verify_output(RESULTS, plan)
        log('Phase B verified all new checkpoint archives, 192 tensors each, and Kaggle receipt for '+ref)
        return
    from kaggle import api
    require(call(api.get_config_value, 'username') == OWNER, 'Wrong Kaggle account')
    if action == 'upload':
        write(STAGING/'upload_started.json', dict(time=now(), ref=ds))
        result = call(api.dataset_create_new, str(DATASET), public=False, quiet=True, convert_to_csv=False)
        log(f"Phase B Kaggle private dataset {ds} response {result.status} {result.error or ''}")
        if result.error:
            raise RuntimeError(result.error)
        wait_private(api, ds)
    elif action == 'push':
        require(read(STAGING/'upload_started.json')['ref'] == ds, 'Dataset changed')
        wait_private(api, ds)
        write(STAGING/'push_started.json', dict(time=now(), sha256=sha(KERNEL/'run.py')))
        result = call(api.kernels_push, str(KERNEL), acc='NvidiaTeslaT4')
        log(f"Phase B Kaggle submission {result.url} v{result.versionNumber} "
            f"{result.error or ''} {result.invalidDatasetSources}")
        if result.error or result.invalidDatasetSources or not result.versionNumber:
            raise RuntimeError('Kaggle submission rejected')
        write(STAGING/'version.json', dict(ref=kernel+'/'+str(result.versionNumber)))
    else:
        monitor(api, action, version_ref(kernel), ds, plan)


if __name__ == '__main__':
    main()

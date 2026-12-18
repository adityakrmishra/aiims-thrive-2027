"""Kaggle entrypoint. stage.py prepends v4 tokenizer, loading and decoding helpers."""
def score(model_bundle, texts, gold, name, out):
    import torch
    model, tokenizer = model_bundle
    ids = {}
    for word in ("Yes", "No", " Yes", " No"):
        tokens = checked(tokenizer.encode, word, add_special_tokens=False)
        if len(tokens) != 1 or checked(tokenizer.decode, tokens) != word:
            raise ValueError((word, tokens))
        ids[word] = tokens[0]
    if list(ids.values()) != [9175, 2665, 7179, 2233]:
        raise ValueError(ids)
    print("Bare labels used. Token IDs", ids, flush=True)
    prompts = format_inputs(tokenizer, texts, "chat")
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [None] * len(order)
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            batch = order[start:start+16]
            enc = checked(tokenizer.__call__, [prompts[i] for i in batch], padding=True,
                          truncation=False, add_special_tokens=False, return_tensors="pt",
                          return_token_type_ids=False).to("cuda:0")
            width = enc["input_ids"].shape[1]
            result = checked(model.generate, **enc, **GENERATION_CONFIG,
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                             use_cache=True, num_beams=1, return_dict_in_generate=True,
                             output_logits=True, top_p=1.0, top_k=0, repetition_penalty=1.0)
            if not all(torch.isfinite(step).all() for step in result.logits):
                raise FloatingPointError("nonfinite logits")
            new = result.sequences[:, width:].cpu()
            decoded = checked(tokenizer.batch_decode, new, skip_special_tokens=True,
                              clean_up_tokenization_spaces=False)
            logits = result.logits[0].double()
            pair = logits[:, [ids["Yes"], ids["No"]]]
            log_z = torch.logsumexp(logits, dim=1)
            mass = torch.exp(pair - log_z[:, None]).sum(1)
            prob = torch.softmax(pair, dim=1)[:, 0]
            if not ((mass > 0) & (mass <= 1 + 1e-12)).all():
                raise ValueError("invalid Yes+No mass")
            for j,i in enumerate(batch):
                pred,status = parse_prediction(decoded[j])
                outputs[i] = dict(id=i, gold=gold[i], greedy_pred=pred, raw=decoded[j],
                                  parse_status=status, first_token=int(new[j,0]),
                                  p_yes=prob[j].item(), raw_yes_no_mass=mass[j].item(),
                                  yes_logit=pair[j,0].item(), no_logit=pair[j,1].item(),
                                  log_z=log_z[j].item(), logit_margin=(pair[j,0]-pair[j,1]).item())
            del logits, result, enc
            if start % 320 == 0 or start+len(batch)==len(order):
                print(name, "Decoded", start+len(batch), "of", len(order), flush=True)
    with (out / (name+'.jsonl')).open('x', encoding='utf8') as f:
        for r in outputs:
            f.write(json.dumps(r, allow_nan=False)+'\n')
    masses = [r['raw_yes_no_mass'] for r in outputs]
    return dict(token_ids=ids, mass_min=min(masses), mass_mean=sum(masses)/len(masses),
                mass_max=max(masses), first_other=sum(r['first_token'] not in [9175,2665] for r in outputs))


def run_logits():
    import torch
    out = Path('/kaggle/working')
    args = parse_args()
    if not args.four or hashlib.sha256(args.test_file.read_bytes()).hexdigest() != TEST_SHA256:
        raise ValueError("wrong inputs")
    df = pd.read_json(args.test_file, lines=True)
    if df.label.value_counts().to_dict() != {0:2494,1:641}:
        raise ValueError("wrong test counts")
    report = manifest(args)
    report['mass_checks'] = {}
    for key in FOUR:
        name = 'noisy' if key=='baseline' else key
        print('Starting',name,flush=True)
        bundle = load_model_for_inference(getattr(args,key+'_checkpoint'), MODEL_ID)
        try:
            h = bundle[0].ade_weight_digest
            if h != EXPECTED_WEIGHTS[key] or h in report['loaded_adapter_sha256'].values():
                raise ValueError("loaded weight fingerprint")
            report['loaded_adapter_sha256'][key] = h
            print(name,'FP16 adapter SHA-256',h,flush=True)
            report['mass_checks'][name] = score(bundle, df.text.tolist(), df.label.tolist(), name, out)
            print(name,report['mass_checks'][name],flush=True)
        finally:
            del bundle
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print(name,'released',torch.cuda.memory_allocated(),flush=True)
    report['finished'] = datetime.now(timezone.utc).isoformat()
    (out/'manifest.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    run_logits()

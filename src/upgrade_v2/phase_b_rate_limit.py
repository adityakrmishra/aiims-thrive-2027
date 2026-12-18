"""One user-authorized extra attempt for the rejected request, never a fresh upload."""
from datetime import datetime, timezone
import argparse
import phase_b_train as b

NAME = 'asymmetric_fn_cleanlab'
DATASET = 'cff39c30-8311-48c9-aa7a-28846bc5aa0e'
KEY = 'ade-b-asymmetric-fn-cleanlab-05d5cae5a879'


def check(s, current):
    b.validate_selection(s['selected_conditions'])
    e = s['runs'][NAME]
    b.require(e['dataset_id'] == DATASET and e['idempotency_key'] == KEY and
              e['submission_state']=='uncertain' and 'experiment_id' not in e and
              'additional_attempt_at' not in e and e['dataset_row_count']==16073 and
              e['history'][-1]['event']=='submission uncertain, no retry RateLimitError',
              'The specific rejected request is no longer eligible')
    elapsed=(current-datetime.fromisoformat(e['history'][-1]['at'])).total_seconds()
    b.require(elapsed>=1172, 'Cooldown active')
    b.require(e['requested_config']==dict(dataset_id=DATASET,**s['requested_settings']),'Settings changed')
    b.require(not (b.DEST/NAME).exists() and not (b.DEST/(NAME+'.tgz')).exists(),'Unexpected checkpoint')
    return e


def one(s,c):
    e=check(s, datetime.now(timezone.utc))
    status=b.read_api(c.datasets.get_status,DATASET)
    b.require(status.status=='succeeded' and status.row_count==16073,'Wrong upload')
    b.no_duplicates(c,NAME,DATASET)
    runs=b.read_api(c.autoscientist.list,limit=100).runs
    b.require(len(runs)<100 and not any(r.dataset_id==DATASET for r in runs),'Unresolved duplicate')
    b.require(all(any(r.id==s['runs'][k]['experiment_id'] and r.status not in ('failed','cancelled')
                      for r in runs) for k in b.SELECTED[:3]),'Existing run not found or failed')
    b.mark(s,NAME,'duplicate checks clear after HTTP 429. One additional user-approved submission, same idempotency key',
           additional_attempt_at=b.now(),prior_http=429,cooldown_seconds=1172,submission_state='submitting')
    try:
        result=b.call(c.autoscientist.create,idempotency_key=KEY,**e['requested_config'])
    except Exception as exc:
        b.mark(s,NAME,'no more submissions '+type(exc).__name__,submission_state='uncertain')
        raise
    b.record_run(s,NAME,result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved-one-attempt',action='store_true',required=True)
    parser.parse_args()
    plan=b.preflight()
    with b.exclusive():
        state=b.load(plan)
        client=b.client(True)
        b.check_bindings(client,plan['requested_settings'])
        one(state,client)

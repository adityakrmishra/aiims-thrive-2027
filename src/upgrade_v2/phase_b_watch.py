"""Read-only API watcher. No training or uploads. Refresh shared state between rounds."""
import time
import phase_b_train as b


def main():
    c=b.client(True)
    plan=b.preflight()
    b.check_bindings(c,plan['requested_settings'])
    start=time.monotonic()
    last=0
    while True:
        with b.exclusive():
            s=b.load(plan)
            active=[k for k,r in s['runs'].items() if r.get('experiment_id') and not r.get('verified_at')]
            if not active:
                print("No submitted jobs left to monitor",flush=True)
                return
            for k in active:
                e=s['runs'][k]
                result=b.read_api(c.autoscientist.get,e['experiment_id'])
                b.record_run(s,k,result)
                if result.status=='succeeded':
                    b.download(s,k,c)
            if time.monotonic()-last>120:
                print(b.now(),{k:(e.get('status'),e.get('iterations_completed'),bool(e.get('verified_at')))
                               for k,e in s['runs'].items()},flush=True)
                last=time.monotonic()
            if all(s['runs'][k].get('verified_at') for k in active):
                return
        if time.monotonic()-start>14400:
            raise TimeoutError("Poll timeout. Monitor existing IDs only.")
        time.sleep(45)

if __name__=='__main__':
    main()

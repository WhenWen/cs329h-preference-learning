"""n102: rerun an n16i cell (snapshot of commit 514b9ffd) with a per-item wall cap on make_record.

r13455 (Qwen3.5-0.8B, vLLM bf16, 160 items) finished inference at 07:44 UTC and then spent more than 9 hours in the exact
rational maximal-lottery LP (sympy simplex, sim/n16/exact_lottery.py) inside make_record for one item. The cell already
treats a make_record exception as a per-item statistics failure (counted in make_record_failures; the item's pairs, which
carry the prevalence numbers, are still written). This wrapper only turns "more than --item-cap seconds" into such a
failure. Everything else is sim.n16i.cell unchanged. Run with the snapshot directory as the working directory.
"""
import os
import signal
import sys
import runpy


class ItemTimeout(BaseException):
    pass


def main():
    cap = int(os.environ.get('N102_ITEM_CAP', '20'))
    sys.path.insert(0, os.getcwd())
    import sim.n16.run as R
    orig = R.make_record
    timed_out = []

    def on_alarm(signum, frame):
        raise ItemTimeout()

    signal.signal(signal.SIGALRM, on_alarm)

    def make_record(item, prs):
        signal.alarm(cap)
        try:
            return orig(item, prs)
        except ItemTimeout:
            timed_out.append(item['id'])
            print(f'N102 make_record wall cap {cap}s hit on {item["id"]}', flush=True)
            raise TimeoutError(f'make_record exceeded {cap}s') from None
        finally:
            signal.alarm(0)

    R.make_record = make_record
    sys.argv = ['sim.n16i.cell'] + sys.argv[1:]
    try:
        runpy.run_module('sim.n16i.cell', run_name='__main__', alter_sys=True)
    finally:
        print(f'N102 make_record timeouts: {len(timed_out)} {timed_out}', flush=True)


if __name__ == '__main__':
    main()

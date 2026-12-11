"""Run the lines of a job list in parallel, from the repository root.

Every line is one run, `python -m quantileadam.<module> <args> --out results/<grid>/<task>/<run>.json`. A run whose
output file exists is skipped, so an interrupted grid resumes where it stopped. With --gpus, runs are spread over
the listed GPUs (at most --per-gpu at a time on each); otherwise they run on the CPU.

    python experiments/run_jobs.py experiments/jobs/ordinal_final.txt --workers 6
    python experiments/run_jobs.py experiments/jobs/kan_final.txt --gpus 0,1 --per-gpu 3
"""
import argparse, os, re, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('jobs')
    pa.add_argument('--workers', type=int, default=4, help='parallel runs on the CPU')
    pa.add_argument('--gpus', default='', help='comma-separated GPU ids, e.g. 0,1')
    pa.add_argument('--per-gpu', type=int, default=3)
    a = pa.parse_args()
    lines = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith('#')]
    todo = [l for l in lines if not os.path.exists(os.path.join(ROOT, re.search(r'--out (\S+)', l).group(1)))]
    print(f'{len(lines)} runs, {len(lines) - len(todo)} done, {len(todo)} to run', flush=True)
    gpus = [g for g in a.gpus.split(',') if g]
    slots = [g for g in gpus for _ in range(a.per_gpu)] or [None] * a.workers
    free, lock = list(slots), threading.Lock()

    def run(line):
        with lock:
            slot = free.pop()
        try:
            out = os.path.join(ROOT, re.search(r'--out (\S+)', line).group(1))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            cmd = re.sub(r'^python\b', sys.executable, line)
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONPATH=os.path.join(ROOT, 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
            if slot is None:
                env['CUDA_VISIBLE_DEVICES'] = ''
                if 'quantileadam.train' in cmd:
                    cmd += ' --device cpu'
            else:
                env['CUDA_VISIBLE_DEVICES'] = slot
            with open(out[:-5] + '.log', 'w') as log:
                code = subprocess.call(cmd, shell=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(('ok    ' if code == 0 else f'FAILED({code}) ') + os.path.relpath(out, ROOT), flush=True)
            return code
        finally:
            with lock:
                free.append(slot)

    with ThreadPoolExecutor(len(slots)) as ex:
        codes = list(ex.map(run, todo))
    print(f'done: {sum(c == 0 for c in codes)} of {len(codes)} runs succeeded', flush=True)


if __name__ == '__main__':
    main()

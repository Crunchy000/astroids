#!/usr/bin/env python3
"""Client for the Colab job server: run code remotely with retries, submit jobs, wait, fetch files."""
import subprocess, sys, json, time, os
S = os.environ.get('CS', 'dct')
def rexec(code, timeout=300, tries=4):
    last = ''
    for k in range(tries):
        try:
            r = subprocess.run(['colab', 'exec', '-s', S], input=code.encode(), capture_output=True, timeout=timeout)
            out = r.stdout.decode('utf-8', 'replace') + r.stderr.decode('utf-8', 'replace')
            out = '\n'.join(l for l in out.splitlines() if not l.startswith('[colab]'))
            if 'Connection was lost' in out or ('Traceback (most recent call last)' in out and 'colab_cli' in out):
                last = out[-500:]; time.sleep(5 + 5 * k); continue
            return out
        except subprocess.TimeoutExpired:
            last = 'timeout'; time.sleep(5)
    raise RuntimeError('remote exec failed: ' + last)
def sh(cmd, **kw):
    return rexec(("import subprocess\nr = subprocess.run(%r, shell=True, capture_output=True)\n"
                  "print(r.stdout.decode('utf-8','replace')[-12000:], r.stderr.decode('utf-8','replace')[-4000:])\n") % cmd, **kw)
def submit(name, job):
    code = ("import json, os\nn=%r\np=%r\ntry: os.remove(f'/content/dc/out/{n}.done.json')\nexcept FileNotFoundError: pass\n"
            "open(f'/content/dc/{n}.tmp','w').write(p)\nos.replace(f'/content/dc/{n}.tmp', f'/content/dc/jobs/{n}.json')\nprint('QUEUED')\n") % (name, json.dumps(job))
    out = rexec(code); assert 'QUEUED' in out, out
def wait(name, poll=20, maxwait=5400):
    t0 = time.time()
    while time.time() - t0 < maxwait:
        time.sleep(poll)
        try: out = rexec("import os\np='/content/dc/out/%s.done.json'\nprint(open(p).read() if os.path.exists(p) else 'PENDING')" % name, tries=2)
        except RuntimeError: continue
        if 'PENDING' not in out and '{' in out:
            try: return json.loads(out[out.index('{'):out.rindex('}') + 1])
            except Exception: continue
    return {'ok': False, 'error': 'still running'}
def download(remote, local, tries=4):
    for k in range(tries):
        subprocess.run(['colab', 'download', '-s', S, remote, local], capture_output=True, timeout=900)
        if os.path.exists(local) and os.path.getsize(local) > 0: return local
        time.sleep(5)
    raise RuntimeError('download failed ' + remote)
if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'sh': print(sh(sys.argv[2]))
    elif cmd == 'run':
        n = sys.argv[2]; submit(n, json.load(open(sys.argv[3])))
        if len(sys.argv) > 4 and sys.argv[4] == 'nowait': print('queued'); sys.exit()
        print(json.dumps(wait(n), indent=1)[:4000])
    elif cmd == 'wait': print(json.dumps(wait(sys.argv[2]), indent=1)[:4000])
    elif cmd == 'get':
        for a in sys.argv[2:]:
            remote, local = a.split('='); download(remote, local); print('got', local)

"""Local page listing the channel batches to review; a click opens a batch's review page.

The list is rebuilt on every load from _output/proposals/channels.json, plus the earlier batches in that folder,
so batches appear while run_channels.py adds videos and drop off once everything in them is decided.

    /Users/pavlo/opt/anaconda3/bin/python review_hub.py   # then open http://127.0.0.1:8770
    REVIEW_HOST=0.0.0.0 python review_hub.py               # on the mini: open http://131.155.233.55:8770 anywhere
                                                           # on the TU/e network (its review pages are served too)

"Push the mapping" commits mapping.csv as it is here onto GitHub's main and pushes it.
"""
import contextlib
import glob
import fcntl
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

from flask import Flask, has_request_context, jsonify, redirect, render_template_string, request

import add_video
import common
import propose_segments as ps
import run_channels as rc
import sync_workers
from utils.analytics import contributors

PORT = 8770
HOST = os.environ.get('REVIEW_HOST', '127.0.0.1')  # 0.0.0.0: reachable from other machines (the review pages too)
app = Flask(__name__)
servers = {}  # channel name -> (review process, its port)
started = {}  # channel name -> when its review page was started

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Batches to review</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22>
<text y=%22.9em%22 font-size=%2290%22>🚙</text></svg>">
<meta http-equiv="refresh" content="3600">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:15px system-ui,sans-serif;margin:24px;max-width:760px;color:#222}
a.b{display:flex;justify-content:space-between;padding:12px 16px;margin:8px 0;border:1px solid #ccc;
 border-radius:8px;text-decoration:none;color:inherit}
a.b:hover{background:#f3f6ff;border-color:#68f}
a.b .rc{display:block;margin-top:3px;color:#8a4b00;font-size:13px}
a.b .ez{display:block;margin-top:3px;color:#1b6e2b;font-size:13px}
a.b .hold{display:block;margin-top:3px;font-size:13px;color:#5a5a5a}a.b .hold:empty{display:none}
a.b.held{opacity:.6}a.b.held .hold{color:#b71c1c;font-weight:600}
a.b .wt{display:block;margin-top:3px;color:#5a5a5a;font-size:13px}
.n{font-weight:600}.s{color:#666}.done{color:#999}
p.ok{color:#888;margin:2px 0;font-size:13px}
#who{margin:4px 0 8px;font-size:14px;color:#555}#who.other{padding:6px 10px;border:1px solid #e0a000;border-radius:6px;
 background:#fff3cd;color:#222}
#who button{padding:4px 12px;font-size:14px;border:1px solid #bbb;border-radius:14px;background:#fff;color:#222;
 cursor:pointer}#who button.on{background:#007bff;border-color:#007bff;color:#fff}
table.days{border-collapse:collapse;margin:8px 0 14px;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
table.days td,table.days th{padding:5px 10px;text-align:right}
table.days th{font-weight:600;color:#555;border-bottom:2px solid #ccc}
table.days td:first-child,table.days th:first-child{text-align:left;white-space:nowrap}
table.days tr:nth-child(even) td{background:#f6f7fa}table.days tr.we td:first-child{color:#888}
table.days td.z{color:#c4c4c4}table.days tr.sum td{border-top:2px solid #ccc;font-weight:600;background:none}
table.days td.bar{width:30%;text-align:left}table.days td.bar i{display:block;height:9px;border-radius:3px;
 background:#68f;min-width:1px}
p.load{color:#666;margin:2px 0;font-size:13px}
p.load b.hi{color:#1b7f3b}p.load b.mid{color:#b26a00}p.load b.lo{color:#b00020}
p.bad{color:#b00020;font-weight:600;margin:4px 0}
details.cookie{margin:6px 0;padding:8px 10px;border:1px solid #e0a000;border-radius:6px}
details.cookie summary{cursor:pointer;color:#b00020;font-weight:600}details.cookie .w{color:#666;font-weight:400;
 font-size:13px}details.cookie ol{margin:8px 0 6px;padding-left:20px;font-size:14px}
.copy{display:flex;gap:8px;align-items:flex-start}.copy code{flex:1;user-select:all;padding:6px 8px;font-size:12px;
 overflow-wrap:anywhere;border:1px solid #ddd;border-radius:4px;background:#f6f6f6}
.copy button{font-size:12px;padding:4px 10px;border:1px solid #ccc;border-radius:4px;background:#fff;cursor:pointer}
.acts{display:flex;gap:8px;margin-top:12px}
button.g{flex:1;padding:10px 8px;font-size:14px;border:0;border-radius:4px;background:#007bff;
 color:#fff;cursor:pointer;
 white-space:nowrap}
button.g:disabled{background:#9bb;cursor:wait}
#pop{position:fixed;left:50%;top:20px;transform:translateX(-50%);max-width:640px;padding:14px 40px 14px 18px;
 border-radius:8px;background:#1e7e34;color:#fff;box-shadow:0 4px 18px rgba(0,0,0,.25);
 font-size:15px;display:none;z-index:9}
#pop.bad{background:#b00020}
#pop button{position:absolute;right:8px;top:8px;border:0;background:none;color:#fff;font-size:18px;cursor:pointer}
html[data-theme=dark]{filter:invert(.9) hue-rotate(180deg);background:#fff}
html[data-theme=dark] img,html[data-theme=dark] iframe,html[data-theme=dark] video,
html[data-theme=dark] .leaflet-container,html[data-theme=dark] .locmap,html[data-theme=dark] .routemap
{filter:invert(1) hue-rotate(180deg)}
#theme{position:fixed;right:12px;bottom:12px;z-index:9999;padding:6px 10px;border:1px solid #bbb;border-radius:16px;
background:#fff;color:#222;font-size:13px;cursor:pointer}
/* phones (iPhone 13 mini: 375 px wide; user, 2026-12-21): one column, rows and buttons big enough for a thumb */
@media (max-width:600px){
body{margin:10px 10px 56px;font-size:16px}h2{font-size:19px;margin:8px 0}
a.b{flex-direction:column;gap:4px;padding:12px;margin:6px 0}a.b>span:last-child{color:#555;font-size:14px}
#who button{padding:9px 14px;font-size:16px}#who .s{display:block;margin-top:4px}
.acts{flex-direction:column}button.g{padding:13px 8px;font-size:16px;white-space:normal}
p.ok,p.load{font-size:14px;line-height:1.5}
table.days{font-size:13px}table.days td,table.days th{padding:4px 5px}table.days td.bar{display:none}
table.days th:last-child,table.days tr.sum td:last-child{display:none}
.copy{flex-direction:column}.copy code{width:100%;box-sizing:border-box}
#pop{left:8px;right:8px;top:8px;transform:none;max-width:none}
#theme{padding:8px 12px}
}
</style>
<script>
// dark unless switched to light; a cookie, not localStorage: the hub and each review page run on their own port,
// and cookies are shared across the ports of a host
(function () {
  const m = document.cookie.match(/(?:^|; )theme=(dark|light)/);
  document.documentElement.dataset.theme = m ? m[1] : 'dark';
  addEventListener('DOMContentLoaded', () => {
    const b = document.createElement('button');
    b.id = 'theme';
    const label = () => { b.textContent = document.documentElement.dataset.theme === 'dark' ? '☀️ Light' : '🌙 Dark'; };
    b.onclick = () => {
      const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = t;
      document.cookie = `theme=${t}; path=/; max-age=31536000; SameSite=Lax`;
      label();
    };
    label();
    document.body.appendChild(b);
  });
})();
</script><script>// Copy of a cookies warning's command: on http too, which has no clipboard API
function copyCmd(b) {
  const code = b.previousElementSibling, r = document.createRange();
  r.selectNodeContents(code);
  const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
  const done = () => { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1500); };
  if (navigator.clipboard && isSecureContext) navigator.clipboard.writeText(code.textContent).then(done);
  else if (document.execCommand('copy')) done();
}
</script><script>// the other pages: their port on the TU/e network; their own name through the Cloudflare
// tunnel on lin4080 (from outside without VPN; user, 2026-11-25)
function goPort(p) {
  if (/^[0-9.]+$|^localhost$|^[[]/.test(location.hostname)) { location.port = p; return; }
  const name = { 8770: 'crowd-review', 8771: 'crowd-status', 8772: 'crowd-dataset', 8090: 'crowd-machines',
                 8773: 'crowd-add' }[p];
  location.href = `https://${name}.mobility-squad.com/`;
}
</script></head><body>
<h2>🚙 Batches to review <span class="s">({{ batches|sum(attribute="waiting") }} videos)</span></h2>
<p id="who">Reviewing as {% for w in reviewers %}<button type="button" data-who="{{ w if not loop.first }}"
 onclick="setReviewer(this.dataset.who)">{{ w }}</button> {% endfor %}<span class="s"></span></p>
<script>
// who reviews in this browser (user, 2026-12-25): videos added while it is on count as theirs, in the table below and
// in the dataset's credits (review pages' Apply, the add_video form). A cookie of 12 h, so a forgotten one ends by
// itself (90 days from a link with their name, as_reviewer); none is Pavlo.
// For all crowd-* pages: the add_video form has a name of its own through the tunnel
const reviewer = () => (document.cookie.match(/(?:^|; )reviewer=(\\w+)/) || [])[1] || '';
function setReviewer(who) {
  const domain = /[.]mobility-squad[.]com$/.test(location.hostname) ? '; domain=mobility-squad.com' : '';
  document.cookie = `reviewer=${who}; path=/; max-age=${who ? 43200 : 0}; SameSite=Lax${domain}`;
  showReviewer();
  showHolds();
}
function showReviewer() {
  const who = reviewer(), line = document.getElementById('who');
  line.classList.toggle('other', !!who);
  line.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.who === who));
  line.querySelector('.s').textContent = who ? `videos added in this browser count as ${who}'s` : '';
}
showReviewer();
addEventListener('focus', showReviewer);
// the batches a reviewer has open now (ps.batch_holder): another's are locked for this one (user, 2026-12-25)
async function showHolds() {
  let holds;
  try { holds = await (await fetch('/holds')).json(); } catch (e) { return; }
  const me = reviewer() || document.querySelector('#who button').textContent;
  document.querySelectorAll('.hold').forEach(x => {
    const h = holds[x.dataset.name];
    x.textContent = !h ? '' : h.who === me ? '👤 you have it open' : `🔒 ${h.who} is reviewing it`;
    x.closest('a').classList.toggle('held', !!h && h.who !== me);
  });
}
addEventListener('DOMContentLoaded', showHolds);
addEventListener('focus', showHolds);
</script>
<p class="ok"><a href="#" onclick="goPort(8771);return false">Pipeline status</a>:
 what each worker does, queues, channels ·
 <a href="#" onclick="goPort(8772);return false">Dataset figures</a>: the README's statistics and figures with
 this mapping, unpushed reviews included (rebuilt nightly) ·
 <a href="#" onclick="goPort(8773);return false">Add a video</a>: the add_video form, into mapping-pavlo.csv
 (Merge mapping-name &amp; push adds them to mapping.csv)</p>
{% if machines %}
<p class="load" title="load over the last 30 min: green busy, amber medium, red low">
{%- for w in machines %}{% if not loop.first %} · {% endif %}<span title="{{ w.what }}">
{{- w.machine }}
{%- if w.pct is not none %} {{ w.kind }} <b class="{{ w.level }}">{{ w.pct }}%</b>
{%- else %}: {{ w.short }}{% endif %}</span>
{%- endfor %}</p>{% endif %}
{% for w in health if not w.ok %}<p class="bad">{{ w.host }}: {{ w.what }}</p>{% endfor %}
{% for c in cookies %}<details class="cookie"><summary>🍪 {{ c.host }} needs new YouTube cookies
 <span class="w">{{ c.why }} · click for what to do</span></summary>
 <ol><li>In a new Incognito window, sign in to YouTube as <b>{{ c.account }}</b>.</li>
 <li>Export the cookies (Get cookies.txt LOCALLY), rename the file to <b>{{ c.file or 'cookies.txt' }}</b>, close
 the window at once.</li>
 <li>On the laptop (TU/e network or VPN):</li></ol>
 <div class="copy"><code>{{ c.how }}</code><button type="button" onclick="copyCmd(this)">Copy</button></div>
</details>{% endfor %}
{% for b in batches %}
<a class="b" href="/open/{{ b.name }}" target="_blank"><span><span class="n">{{ b.name }}</span>
 <span class="hold" data-name="{{ b.name }}"></span>
 <span class="s">{% if b.row %}· row {{ b.row }} {% endif %}· {{ b.state }}</span>
 {%- if b.recheck %}<span class="rc">🔁 {{ b.recheck }}</span>{% endif %}
 {%- if b.wait %}<span class="wt">⏳ {{ b.wait }}</span>{% endif %}
 {%- if b.easy or b.rate %}<span class="ez" title="easy: one town, one segment over nearly the whole video, nothing
doubtful in the note; 84% of such videos were approved as proposed">✅
 {%- if b.rate %} easy channel: {{ b.rate }}% approved as proposed so far{% endif %}
 {%- if b.easy %}{{ ' ·' if b.rate }} {{ b.easy }} easy to add{% endif %}</span>{% endif %}</span>
 <span>{{ b.waiting }} of {{ b.proposed }} to review</span></a>
{% else %}<p>Nothing to review.</p>{% endfor %}
{% if unapplied %}<h2>✅ Approved, not in the mapping yet
 <span class="s">({{ unapplied|sum(attribute="count") }} segments)</span></h2>
<p class="ok">All decided, only Apply missing: open it, press Apply (a segment without a locality needs one first)</p>
{% for u in unapplied %}<a class="b" href="/open/{{ u.name }}"
 target="_blank"><span><span class="n">{{ u.name }}</span>
 <span class="hold" data-name="{{ u.name }}"></span></span>
 <span>{{ u.count }} approved{% if u.no_place %}, {{ u.no_place }} without a locality{% endif %}</span></a>
{% endfor %}{% endif %}
<div class="acts">
<button class="g" title="commit mapping.csv as it is now and push it to GitHub"
 onclick="act(this, '/push_mapping', 'Commit mapping.csv as it is now and push it to GitHub?')"
>Push mapping to GitHub</button>
<button class="g"
 title="add the new videos of the mapping-NAME.csv files on GitHub to mapping.csv,
 make those files copies of it and push all"
 onclick="act(this, '/merge_mapping', 'Add the new videos of the mapping-NAME.csv files on GitHub to mapping.csv, ' +
  'make those files copies of it and push all?')"
 >Merge mapping-name &amp; push</button>
<button class="g" title="bring the workers' new proposals here now, instead of waiting for the hourly sync"
 onclick="act(this, '/fetch_batches')">Fetch new batches</button>
</div>
{% if done %}<details class="done"><summary>All decided ({{ done|length }})</summary>{{ done|join(', ') }}</details>
{%- endif %}
{% if added %}<h2>📥 Videos added per day <span class="s">(last {{ added.days|length }} days)</span></h2>
{% if added.lost %}<p class="warn" style="color:#c62828;font-weight:600">⚠ {{ added.lost|length }} video{{ 's'
 if added.lost|length > 1 }} saved by the add-video form {{ 'are' if added.lost|length > 1 else 'is' }} in no mapping
 file (overwritten?): {{ added.lost[:10]|join(', ') }}
{%- if added.restorable %} <button class="g"
 title="put them back from the form's log as last saved, then merge and push"
 onclick="act(this, '/restore_lost', 'Put {{ added.restorable|length }} lost videos back from the form log, ' +
  'then merge the mapping-NAME files and push?')">Restore {{ added.restorable|length }} from the form log</button>
{%- endif %}{% if added.restorable|length < added.lost|length %} <span style="font-weight:normal">(saved before the
 form kept a log of its saves: enter {{ 'them' if added.lost|length - added.restorable|length > 1 else 'it' }} again
 in the form)</span>{% endif %}</p>{% endif %}
<p class="ok">By who added them (the mapping file each first appeared in), as of {{ hm(added.built) }}; Applies
 count within 10 minutes, pushed videos from the nightly build with the dataset figures</p>
<table class="days"><tr><th>day</th>{% for who in added.people %}<th>{{ who }}</th>{% endfor %}<th>all</th>
<th></th></tr>
{% for d in added.days %}<tr{% if d.weekend %} class="we"{% endif %}><td>{{ d.label }}{% if d.partial %}
 <span class="s">(so far)</span>{% endif %}</td>
{% for who in added.people %}{% set n = d.counts.get(who, 0) %}<td{% if not n %} class="z"{% endif %}>
{{- '{:,}'.format(n) if n else '–' }}</td>{% endfor %}
{% set n = d.counts.values()|sum %}<td{% if not n %} class="z"{% endif %}>
<b>{{ '{:,}'.format(n) if n else '–' }}</b></td>
<td class="bar"><i style="width:{{ (100 * n / added.most)|round(1) if added.most else 0 }}%"></i></td></tr>{% endfor %}
<tr class="sum"><td>{{ added.days|length }} days</td>
{% for who in added.people %}<td>{{ '{:,}'.format(added.total.get(who, 0)) }}</td>{% endfor %}
<td><b>{{ '{:,}'.format(added.total.values()|sum) }}</b></td><td></td></tr></table>{% endif %}
<div id="pop"><span id="popmsg"></span>
<button onclick="this.parentNode.style.display='none'" title="close">&times;</button></div>
<script>
// the buttons work in the background and say how it went in a popup here (user, 2026-10-13)
async function act(btn, url, question) {
  if (question && !confirm(question)) return;
  const label = btn.textContent;
  btn.disabled = true; btn.textContent = 'Working…';
  let msg, ok;
  try {
    const r = await fetch(url, {method: 'POST'});
    ({msg, ok} = await r.json());
  } catch (e) { msg = 'The hub did not answer: ' + e; ok = false; }
  btn.disabled = false; btn.textContent = label;
  const pop = document.getElementById('pop');
  document.getElementById('popmsg').textContent = msg;
  pop.className = ok ? '' : 'bad'; pop.style.display = 'block';
  clearTimeout(pop.timer);
  if (ok) pop.timer = setTimeout(() => { pop.style.display = 'none'; }, 15000);
}
</script>
<p class="s">Updates every hour (reload for the latest). <a href="/lessons">Review lessons</a>: what the nightly
check (from 04:45, after 50 new reviews) found in your reviews, with rule changes to apply by hand.</p>
</body></html>"""


@contextlib.contextmanager
def not_applying(name):
    """True when batch name's review page is not in an Apply, and then none starts there until the block ends (its
    Apply waits for this lock): a page is stopped only between Applies (ps.apply_lock_path). False when one runs."""
    with open(ps.apply_lock_path(os.path.join(rc.ROOT, name, 'plan.json')), 'w') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def stop_finished_pages():
    """Stop the review pages of batches with nothing left to review: they stayed up for days (user, 2026-10-17);
    /open starts one again. Only an hour after the plan last changed: a page went offline right after its last
    decision (user, 2026-10-17). Under the locks a page writes mapping.csv and its plan with, so none stops
    mid-Apply (a kill there truncated mapping.csv, 2026-10-05); in a page's order, its plan's then the mapping's:
    the other way round a page applying waits for the mapping while this waits for its plan (2026-10-23)."""
    for name, (proc, _) in list(servers.items()):
        plan = os.path.join(rc.ROOT, name, 'plan.json')
        if proc.poll() is None and (review_counts(name)[0] or time.time() - os.path.getmtime(plan) < 3600):
            continue
        with not_applying(name) as idle:
            if not idle:
                continue
            with ps.plan_lock(plan), ps.plan_lock(add_video.FILE_PATH):
                proc.terminate()
                proc.wait()
        del servers[name]


def drop_local_videos():
    """Delete the copies of videos YouTube's embedded player would not play (ps.LOCAL_VIDEOS) of each batch whose
    review is done: nothing left to decide, nothing approved to apply (but segments with no locality, which Apply
    skips), its plan unchanged for an hour (user, 2026-11-01)."""
    for name in os.listdir(rc.ROOT):
        folder, plan = os.path.join(rc.ROOT, name, ps.LOCAL_VIDEOS), os.path.join(rc.ROOT, name, 'plan.json')
        if not os.path.isdir(folder) or not os.path.exists(plan):
            continue
        approved, no_place = approved_unapplied(name)
        # ... nor copies of its next batch coming in (sync_workers.sync: before its plan)
        if (review_counts(name)[0] or approved > no_place or time.time() - os.path.getmtime(plan) < 3600
                or time.time() - os.path.getmtime(folder) < 3600):
            drop_decided_copies(name, folder, plan)
            continue
        shutil.rmtree(folder, ignore_errors=True)
        print(f'{name}: deleted its copies of videos YouTube would not play here', flush=True)


def drop_decided_copies(name, folder, plan):
    """In a batch still under review, delete the copies (ps.LOCAL_KEPT, fetched .mp4) of the videos that need none
    any more: every segment decided and the approved ones applied, or the video no longer proposed; each copy
    untouched for an hour. A batch's copies had waited for its last video: 23 GB of decided videos' copies on mini,
    its disk 94 % full (user, 2026-12-06: "delete some of the old files when they become not needed"). A decision
    changed later plays from YouTube, or from a copy fetched again on the player's error."""
    try:
        with open(plan) as f:
            videos = {p['video']: p for p in json.load(f) if 'video' in p}
    except (OSError, ValueError):
        return
    freed = 0
    for f in os.listdir(folder):
        vid = (f[:-len(ps.LOCAL_KEPT)] if f.endswith(ps.LOCAL_KEPT)
               else f[:-len('.mp4')] if f.endswith('.mp4') else None)
        path = os.path.join(folder, f)
        if vid is None or time.time() - os.path.getmtime(path) < 3600:
            continue
        p = videos.get(vid, {})
        segs = [s for e in p.get('entries', []) for s in e['segments']] if not p.get('exclude') else []
        if any(not s.get('applied') and s.get('decision') in (None, '', 'approve') for s in segs):
            continue
        with contextlib.suppress(OSError):
            size = os.path.getsize(path)
            os.remove(path)
            freed += size
    if freed:
        print(f'{name}: deleted {freed / 1e9:.1f} GB of copies of videos decided', flush=True)


# each plan's counts, kept until its plan.json changes (its size or time): the hub read all ~1,100 plans (144 MB)
# three times a look, 10-16 s with mini busy (user, 2026-12-21: "hub seems to be very slow")
_counts = {}


def plan_counts(name):
    """(videos with something left to decide, videos proposed, approved segments not in the mapping yet, how many of
    those have no locality: Apply skips them) of a batch's plan, as rc.review_counts and approved_unapplied."""
    path = os.path.join(rc.ROOT, name, 'plan.json')
    try:
        st = os.stat(path)
    except OSError:
        return 0, 0, 0, 0
    key = (st.st_mtime_ns, st.st_size)
    if path in _counts and _counts[path][0] == key:
        return _counts[path][1]
    try:
        with open(path) as f:
            plan = [p for p in json.load(f) if 'entries' in p]
    except (OSError, ValueError):  # being written: read again next time
        return 0, 0, 0, 0
    waiting = sum(any(not s.get('decision') and not s.get('applied') for e in p['entries'] for s in e['segments'])
                  for p in plan)
    segs = [(e, s) for p in plan for e in p['entries'] for s in e['segments']
            if s.get('decision') == 'approve' and not s.get('applied')]
    _counts[path] = key, (waiting, len(plan), len(segs), sum(not e.get('locality') for e, _ in segs))
    return _counts[path][1]


def from_plan(name, what, fn):
    """fn(plan) of a batch, kept as plan_counts until its plan.json changes; what names the question (with its
    inputs); None when the plan is missing or unreadable."""
    path = os.path.join(rc.ROOT, name, 'plan.json')
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, what)
    if key in _counts and _counts[key][0] == (st.st_mtime_ns, st.st_size):
        return _counts[key][1]
    try:
        with open(path) as f:
            plan = json.load(f)
    except (OSError, ValueError):
        return None
    _counts[key] = (st.st_mtime_ns, st.st_size), fn(plan)
    return _counts[key][1]


def review_counts(name):
    return plan_counts(name)[:2]


def approved_unapplied(name):
    """(approved segments of the batch not in the mapping yet, how many of them have no locality: Apply skips
    those)."""
    return plan_counts(name)[2:]


def as_reviewer(who):
    """The hub with who reviewing in this browser, from a link to share (user, 2026-12-25):
    https://crowd-review.mobility-squad.com/?reviewer=Shadab, for 90 days as the login lasts, in their own browser
    (the page's buttons: 12 h). Then on to the plain address, so a reload does not undo a switch made there. Pavlo's
    link takes the mark off."""
    names = {w.lower(): w for w in (contributors.MAIN, *contributors.REVIEWERS)}
    who, answer = names.get(who.strip().lower()), redirect('/')
    domain = 'mobility-squad.com' if request.host.split(':')[0].endswith('.mobility-squad.com') else None
    if who == contributors.MAIN:
        answer.delete_cookie('reviewer', path='/', domain=domain)
    elif who:
        answer.set_cookie('reviewer', who, max_age=90 * 86400, path='/', samesite='Lax', domain=domain)
    return answer


@app.route('/')
def index():
    if 'reviewer' in request.args:
        return as_reviewer(request.args['reviewer'])
    stop_finished_pages()
    drop_local_videos()
    try:  # what each worker does now (the pipeline status page, dashboards/pipeline_status.py): its channel and the
        # machines YouTube asks to sign in
        with urllib.request.urlopen('http://127.0.0.1:8771/status.json', timeout=3) as r:
            status = json.load(r)
    except (OSError, ValueError):
        status = {}
    cookies = status.get('cookies', [])
    on = {w['name']: w['host'] for w in status.get('workers', []) if w.get('name') and w.get('host')}
    batches, done, seen = [], [], set()
    for url, c in sorted(rc.load_state().items(), key=lambda kv: kv[1]['status'] != 'processing'):
        if c['name'] in seen:  # a sheet row and its 'refresh:' entry share the folder (CharruaNYC twice, 2026-10-12)
            continue
        seen.add(c['name'])
        waiting, proposed = review_counts(c['name'])
        if waiting:
            # a channel no worker is on now waits its turn behind the one its worker is on (user, 2026-12-07: "why so
            # many videos are showing as still being processed": 3 of 11 such batches had no worker on them)
            state = ('all videos proposed' if c['status'] != 'processing'
                     else 'still being processed' if not status
                     else f"still being processed on {on[c['name']]}" if c['name'] in on
                     else f"queued on {c.get('host') or 'mini'}: more videos to come")
            # without the videos its page holds back until the run has looked up their localities, and not listed
            # when those are all it has (user, 2026-12-09: drivingwalkingtour said "8 of 150 to review", and its
            # page showed none; "just show rows with channels when i can review videos")
            waiting -= locating(c['name']) if c['status'] == 'processing' else 0
            if waiting:
                batches.append(dict(name=c['name'], row=c['row'], state=state, waiting=waiting, proposed=proposed))
        elif proposed:
            done.append(c['name'])
    known = {c['name'] for c in rc.load_state().values()}
    for name in sorted(set(os.listdir(rc.ROOT)) - known):  # batches made before run_channels.py
        waiting, proposed = review_counts(name)
        if waiting:
            batches.append(dict(name=name, row=None, state='earlier batch', waiting=waiting, proposed=proposed))
    try:  # the workers' last check (sync_workers.check_workers, every 15 min on the reviewing machine)
        with open(os.path.join(rc.ROOT, 'worker_health.json')) as f:
            health = json.load(f)
    except (OSError, ValueError):
        health = []
    # "GPU 34%" -> one short coloured figure (user, 2026-10-13: on one line, high and low at a glance)
    for w in health:
        m = re.match(r'(GPU|CPU) (\d+)%$', w.get('what', ''))
        w['kind'], w['pct'] = (m.group(1), int(m.group(2))) if m else (None, None)
        w['machine'] = sync_workers.place(w['host'])[0]
        w['short'] = w['what'] if w.get('what', '').startswith('resting') else w.get('what', '').split(':')[0]
    # one entry a machine, not a worker (user, 2026-12-15: "don't show individual workers, just machines"; a load
    # and a pause were already the machine's, 2026-10-19): its load if a worker is busy, else a rest or pause, else
    # what its first worker does; each worker's state in the entry's tooltip. Problems stay listed by worker.
    machines = {}
    for w in health:
        if w.get('ok'):
            machines.setdefault(w['machine'], []).append(w)
    shown = []
    for name, ws in machines.items():
        busy = max((w for w in ws if w['pct'] is not None), key=lambda w: w['pct'], default=None)
        held = next((w for w in ws if w.get('what', '').startswith(('resting', 'paused'))), None)
        top = busy or held or ws[0]
        shown.append(dict(machine=name, kind=top['kind'], pct=top['pct'], short=top['short'],
                          level=None if top['pct'] is None else 'hi' if top['pct'] >= 60
                          else 'mid' if top['pct'] >= 30 else 'lo',
                          what='\n'.join(f"{w['host']}: {w['what']}" for w in ws)))
    # approved, never applied, nothing left to decide: Apply forgotten, or its answer lost in an outage (user,
    # 2026-10-20); its page open or not (DrivingShetland's open page hid it: user, 2026-10-24); a batch with videos
    # still to decide is in the list above
    unapplied = []
    for name in sorted(os.listdir(rc.ROOT)):
        if os.path.isdir(os.path.join(rc.ROOT, name)) and review_counts(name)[0]:
            continue
        count, no_place = approved_unapplied(name)
        if count:
            unapplied.append(dict(name=name, count=count, no_place=no_place))
    # batches the user reviews later (review_later.json: names; user, 2026-10-21: Scaryscooby proposed again): last
    try:
        with open(os.path.join(rc.ROOT, 'review_later.json')) as f:
            later = set(json.load(f))
    except (OSError, ValueError):
        later = set()
    rechecked, waits = recheck_open(), reanalysing_open()
    for b in batches:
        b['wait'] = waits.get(b['name'])
        b['easy'], rate = easy_open(b['name'])
        b['rate'] = rate if rate is not None and rate >= 100 * EASY_RATE else None
        if b['name'] in later:
            b['state'] = 'for later · ' + b['state']
        if b['name'] in rechecked:
            n, why = rechecked[b['name']]
            b['recheck'] = f"{n} video{'s' if n > 1 else ''} offered again to check: {why}"
    # ... and those with the most re-offered videos to check first (user, 2026-12-02: "which one is best to check
    # next"); a batch for later stays last, one being analysed again just before it
    batches.sort(key=lambda b: (b['name'] in later, b['name'] in waits, -rechecked.get(b['name'], (0,))[0]))
    return render_template_string(PAGE, batches=batches, done=done, health=health, machines=shown,
                                  cookies=cookies, unapplied=unapplied, added=load_added(), hm=day_time,
                                  reviewers=(contributors.MAIN, *contributors.REVIEWERS))


# batches whose open videos were offered again after a fix ({batch: {"videos": [...], "why": "..."}}; user,
# 2026-12-02: "label such batches ... for me to know which one is best to check next")
RECHECK = os.path.join(rc.ROOT, 'rechecked.json')


def recheck_open():
    """{batch: (how many of its re-offered videos are still undecided, why they were offered again)}."""
    try:
        with open(RECHECK) as f:
            marked = json.load(f)
    except (OSError, ValueError):
        return {}
    out = {}
    for name, x in marked.items():
        vids = frozenset(x.get('videos') or [])
        n = from_plan(name, ('recheck', vids), lambda plan: sum(
            1 for p in plan if p['video'] in vids and p.get('entries')
            and not any(g.get('decision') or g.get('applied') for e in p['entries'] for g in e['segments'])))
        if n:
            out[name] = (n, x.get('why') or '')
    return out


# videos being analysed again outside the workers (reanalysing.json: {batch: {'videos': [...], 'why': ..., 'where':
# ...}}), written when such a run starts and its batch taken out by the script that merges it back: a decision made
# meanwhile keeps the old proposal, so the batch says to wait (user, 2026-12-05: passeios_no_rio_com_uber's 301
# videos re-analysed with the GPS and clock overlay, and its batch on the hub looked ready to review)
REANALYSING = os.path.join(rc.ROOT, 'reanalysing.json')


def locating(name):
    """How many videos of a batch still running its review page holds back until the run has looked up their
    localities at its end (propose_segments.unlocated)."""
    return from_plan(name, 'locating', lambda plan: len(ps.unlocated(plan))) or 0


# Channels easy to add (user, 2026-12-27: "show which channels are easy to add on review hub too"). Of 28,793 videos
# decided, 58% were approved as proposed; of those with one town, one segment over EASY_SHARE of the video and nothing
# doubtful in the note 84%, but 48% in channels where under EASY_POOR of the videos were; in channels where EASY_RATE+
# were, 89% of all videos. A channel's own rate counts from EASY_MIN decided videos on.
EASY_SHARE, EASY_RATE, EASY_POOR, EASY_MIN = 0.9, 0.8, 0.5, 10


def as_proposed(p):
    """Whether a decided video was approved as proposed: every segment, nothing edited since its first undo copy."""
    def content(x):
        return x.get('vehicle_type'), sorted(
            (str(e.get('locality')), s['start'], s['end'], str(s.get('night')))
            for e in x.get('entries', []) for s in e['segments'])

    if not all(s.get('decision') == 'approve' or s.get('applied') for e in p['entries'] for s in e['segments']):
        return False
    first = (p.get('undo') or [p])[0]
    try:
        first = json.loads(first) if isinstance(first, str) else first
    except ValueError:
        first = p
    return 'entries' not in first or content(first) == content(p)


def easy_open(name):
    """(how many videos still undecided are easy to add, the % of the channel's decided videos approved as proposed or
    None before EASY_MIN of them) of a batch."""
    def count(plan):
        easy, done = 0, []
        for p in plan:
            segs = [s for e in p.get('entries', []) for s in e['segments']]
            left = [s for s in segs if not s.get('decision') and not s.get('applied')]
            if segs and not left:
                done.append(as_proposed(p))
            if len(left) != 1 or len(segs) != 1 or not p['entries'][0].get('locality') or ps.doubtful(p.get('note')):
                continue
            try:
                with open(os.path.join(rc.ROOT, name, f"{p['video']}_meta.json")) as f:
                    length = json.load(f).get('duration')
            except (OSError, ValueError):
                continue
            easy += bool(length) and segs[0]['end'] - segs[0]['start'] >= EASY_SHARE * length
        rate = sum(done) / len(done) if len(done) >= EASY_MIN else None
        return 0 if rate is not None and rate < EASY_POOR else easy, None if rate is None else round(100 * rate)
    return from_plan(name, 'easy', count) or (0, None)


def reanalysing_open():
    """{batch: what to say of its videos still undecided here that are being analysed again}."""
    try:
        with open(REANALYSING) as f:
            marked = json.load(f)
    except (OSError, ValueError):
        return {}
    out = {}
    for name, x in marked.items():
        vids = frozenset(x.get('videos') or [])
        n = from_plan(name, ('reanalysing', vids), lambda plan: sum(
            1 for p in plan if p['video'] in vids and not any(
                g.get('decision') or g.get('applied') for e in p.get('entries', []) for g in e['segments'])))
        if n:
            why = f" ({x['why']})" if x.get('why') else ''
            where = f" on {x['where']}" if x.get('where') else ''
            out[name] = (f"{n} video{'s' if n > 1 else ''} being analysed again{why}{where}: wait for them, a "
                         'decision now keeps the old proposal')
    return out


ADDED = os.path.join(rc.ROOT, 'added_videos.json')  # dashboards/added_videos.py, nightly (build_dataset_page.sh)


ADDED_EVERY_S = 600  # rebuilt this often while the hub is looked at, for today's Applies (~2 s, in the background)
_added_build = [None]  # its running rebuild


def load_added():
    """The videos each person added on each of the last days (dashboards/added_videos.py), with each person's total;
    None before its first build. Older than ADDED_EVERY_S: rebuilt in the background for the next look (user,
    2026-12-08: "Tue 8 Dec (so far) shows nothing", as only the nightly build made it)."""
    try:
        old = time.time() - os.path.getmtime(ADDED) > ADDED_EVERY_S
    except OSError:
        old = False
    if old and (_added_build[0] is None or _added_build[0].poll() is not None):
        _added_build[0] = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                         'dashboards', 'added_videos.py')],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with open(ADDED) as f:
            added = json.load(f)
    except (OSError, ValueError):
        return None
    added['restorable'] = sorted(form_saves(added.get('lost', [])))
    added['total'] = {who: sum(d['counts'].get(who, 0) for d in added['days']) for who in added['people']}
    added['most'] = max((sum(d['counts'].values()) for d in added['days']), default=0)  # the longest bar
    built = time.strftime('%Y-%m-%d', time.localtime(added['built']))
    for d in added['days']:  # "Fri 23 Oct"; the day of the build only up to then
        t = time.strptime(d['day'], '%Y-%m-%d')
        d.update(label=time.strftime('%a %-d %b', t), weekend=t.tm_wday >= 5, partial=d['day'] == built)
    return added


def day_time(t):
    return time.strftime('%d %b %H:%M', time.localtime(t))


@app.route('/holds')
def holds():
    """{batch: {who, min}} of the batches a reviewer has open now."""
    found = {os.path.basename(os.path.dirname(p)): ps.batch_holder(os.path.dirname(p))
             for p in glob.glob(os.path.join(rc.ROOT, '*', ps.HOLD_FILE))}
    return jsonify({name: h for name, h in found.items() if h})


@app.route('/open/<name>')
def open_batch(name):
    if not os.path.exists(os.path.join(rc.ROOT, name, 'plan.json')):
        return 'unknown batch', 404
    proc, port = servers.get(name, (None, None))
    # a page started before the review code last changed starts again with it (user, 2026-10-19: the player stayed
    # small on open pages), under the locks a page writes with, so none stops mid-Apply
    # and only between Applies: one stopped mid-Apply left a segment in the mapping not marked applied (LjW6xBwuZbo,
    # 2026-12-08); while one runs, the page as it is (new code at the next open)
    # ... nor under another reviewer who has it open (it would move to another port; 2026-12-25)
    holder = ps.batch_holder(os.path.join(rc.ROOT, name))
    if proc is not None and proc.poll() is None and started.get(name, 0) < os.path.getmtime(ps.__file__) \
            and (not holder or holder['who'] == (request.cookies.get('reviewer') or contributors.MAIN)):
        with not_applying(name) as idle:
            if idle:
                with ps.plan_lock(add_video.FILE_PATH), ps.plan_lock(os.path.join(rc.ROOT, name, 'plan.json')):
                    proc.terminate()
                    proc.wait()
    if proc is None or proc.poll() is not None:
        with socket.socket() as s:
            s.bind((HOST, 0))
            port = s.getsockname()[1]
        plan = os.path.join(rc.ROOT, name, 'plan.json')
        # the review page opens the system browser by itself; here the click already opens it
        code = ('import webbrowser; webbrowser.open = lambda *a, **k: None; import propose_segments as ps; '
                f'ps.review({plan!r}, {port})')
        proc = subprocess.Popen([sys.executable, '-c', code])
        servers[name], started[name] = (proc, port), time.time()
        # on to the page once it answers: it takes 4 s or more to start on a busy mini, and a fixed 3 s wait sent
        # the browser to a page not there yet (user, 2026-10-16)
        # in the theme of the hub and review pages (cookie theme, dark unless switched to light; user, 2026-11-15)
        return render_template_string(
            '<!doctype html><meta charset="utf-8"><title>Starting…</title>'
            '<style>body{font:15px system-ui,sans-serif;margin:24px;color:#222;background:#fff}'
            'html[data-theme=dark] body{color:#e6e6e6;background:#1a1a1a}</style>'
            '<script>const m = document.cookie.match(/(?:^|; )theme=(dark|light)/);'
            'document.documentElement.dataset.theme = m ? m[1] : "dark";</script>'
            '<meta http-equiv="refresh" content="90;url={{u}}">Starting the review page…'
            '<script>const u = "{{u}}";'
            '(async function go() { try { const r = await fetch(u, { mode: "no-cors" });'
            ' if (r.type === "opaque" || r.ok) location.href = u; else setTimeout(go, 1000); }'
            ' catch (e) { setTimeout(go, 1000); } })();</script>',
            u=page_url(port))
    return redirect(page_url(port))


def here():
    """The hub's address as the browser reached it (127.0.0.1 here, the mini's address from another machine)."""
    return request.host.rsplit(':', 1)[0]


def page_url(port):
    """Where the browser finds a batch's review page: its own port on the TU/e network; through the hub's
    Cloudflare tunnel (a host name, https://crowd-review.mobility-squad.com, from outside without VPN; user,
    2026-11-25) under /b/PORT/ of the hub, which passes it on (the review pages use relative URLs only)."""
    if re.fullmatch(r'[\d.]+|localhost|\[[\da-fA-F:]+\]', here()):
        return f'http://{here()}:{port}/'
    return f'/b/{port}/'


@app.route('/b/<int:port>', methods=['GET', 'POST', 'HEAD'])
@app.route('/b/<int:port>/', methods=['GET', 'POST', 'HEAD'])
@app.route('/b/<int:port>/<path:sub>', methods=['GET', 'POST', 'HEAD'])
def batch_page(port, sub=''):
    """A review page passed on through the hub (see page_url); only the ports of the pages the hub started."""
    if port not in {p for _, p in servers.values()}:
        return 'no review page there (open the batch from the hub again)', 404
    if not request.path.startswith(f'/b/{port}/'):
        return redirect(f'/b/{port}/')
    url = f'http://127.0.0.1:{port}/{sub}' + (f'?{request.query_string.decode()}' if request.query_string else '')
    keep = ('Content-Type', 'Range', 'If-None-Match', 'If-Modified-Since', 'Cookie', 'Accept')
    headers = {k: v for k, v in request.headers.items() if k in keep}
    req = urllib.request.Request(url, data=request.get_data() if request.method == 'POST' else None,
                                 headers=headers, method=request.method)
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:  # the page's own error answers (an alert's text) go through as they are
        resp = e
    except OSError as e:
        return f'the review page does not answer ({e}); open the batch from the hub again', 502
    out = {k: v for k, v in resp.headers.items()
           if k in ('Content-Type', 'Content-Length', 'Content-Range', 'Accept-Ranges', 'Cache-Control', 'ETag',
                    'Last-Modified', 'Set-Cookie', 'Content-Disposition')}
    if (loc := resp.headers.get('Location')):
        out['Location'] = f'/b/{port}{loc}' if loc.startswith('/') else loc

    def body():
        with resp:
            while chunk := resp.read(256 * 1024):
                yield chunk
    return app.response_class(body(), status=resp.status if hasattr(resp, 'status') else resp.code, headers=out,
                              direct_passthrough=True)


def git(*args, check_tree=False, **kw):
    """git in the mapping's checkout; check_tree: a path missing from the tree gives '' instead of an error."""
    r = subprocess.run(['git', *args], capture_output=True, text=True, check=not check_tree,
                       cwd=os.path.dirname(os.path.abspath(add_video.FILE_PATH)), **kw)
    return r.stdout.strip() if r.returncode == 0 else ''


def pushed_by():
    """(name, email) of the reviewer other than Pavlo who pushes from the hub ("Reviewing as"), whose commit it then is
    (user, 2026-12-27); None for Pavlo, a reviewer without an account in contributors.HUB_AUTHORS and a job."""
    return contributors.HUB_AUTHORS.get(request.cookies.get('reviewer')) if has_request_context() else None


def commit_to_github(files, message):
    """Commit these files as they are here onto GitHub's main and push: the commit is built from origin/main with only
    these files replaced, so this checkout's other files and branch are left as they are. Returns the commit, or None
    when GitHub has them already. Call with git fetched. With mapping.csv, the videos it no longer has leave every
    mapping-NAME.csv in the same commit (forget_in_copies): hold the locks of LOCAL_MAPPINGS then."""
    blobs = {f: git('hash-object', '-w', f) for f in files}
    there = git('rev-parse', f'origin/main:{MAPPING}', check_tree=True)
    # a mapping.csv pushed whole undid what reached GitHub meanwhile (2026-10-21: Shadab's cut-time splits of 51
    # videos, reverted by the traffic index job): only one with GitHub's changes taken in (pull_github_mapping)
    if MAPPING in blobs and there not in (merged_with, git('rev-parse', mapping_base(), check_tree=True)):
        raise RuntimeError('GitHub has mapping.csv changes not taken in here: push it with push_mapping')
    if MAPPING in blobs and (gone := removed_videos()):
        more = forget_in_copies(gone, files)
        blobs.update({n: b for n, (b, _) in more.items()})
        message += ''.join(f'\n{n}: {k} entries of videos taken out of mapping.csv taken out too'
                           for n, (_, k) in more.items() if k)
    if all(git('rev-parse', f'origin/main:{f}', check_tree=True) == b for f, b in blobs.items()):
        if MAPPING in blobs:
            record_pushed(blobs[MAPPING])
        return None
    index = os.path.join(git('rev-parse', '--absolute-git-dir'), 'push-mapping.index')
    env = {**os.environ, 'GIT_INDEX_FILE': index}
    git('read-tree', 'origin/main', env=env)
    for f, b in blobs.items():
        # the mode GitHub has for it (README.md is 100755: 0fe339a9 made it 100644, 2026-10-17); a new file 100644
        mode = (git('ls-tree', 'origin/main', '--', f).split() or ['100644'])[0]
        git('update-index', '--add', '--cacheinfo', f'{mode},{b},{f}', env=env)
    tree = git('write-tree', env=env)
    os.remove(index)
    env = dict(os.environ)
    if who := pushed_by():
        env.update(GIT_AUTHOR_NAME=who[0], GIT_AUTHOR_EMAIL=who[1], GIT_COMMITTER_NAME=who[0],
                   GIT_COMMITTER_EMAIL=who[1])
        message += f'\n\n{contributors.HUB_TRAILER}'
    commit = git('commit-tree', tree, '-p', 'origin/main', '-m', message, env=env)
    git('push', '-q', 'origin', f'{commit}:refs/heads/main')
    if MAPPING in blobs:
        record_pushed(blobs[MAPPING])
    return commit


merged_with = None  # GitHub's mapping.csv (blob) pull_github_mapping last took the changes of


def record_pushed(blob):
    with open(os.path.join(git('rev-parse', '--absolute-git-dir'), 'mapping-pushed'), 'w') as f:
        f.write(blob)


def mapping_videos(table):
    return {v for cell in table['videos'] for v in add_video._parse_flat_list_cell(cell)}


def removed_videos():
    """The videos GitHub's mapping.csv has and this one does not: taken out here, as pull_github_mapping has brought
    in what GitHub added (commit_to_github refuses a mapping.csv without that). Call with git fetched."""
    there = pd.read_csv(io.StringIO(git('show', f'origin/main:{MAPPING}')))
    return mapping_videos(there) - mapping_videos(add_video.load_csv(add_video.FILE_PATH))


def without_videos(table, gone):
    """Mapping table without the videos gone (their place in every column taken out), rows left with none dropped and
    ids 1..n. Returns (table, entries taken out)."""
    taken, empty = 0, []
    for i in table.index:
        vids = add_video._parse_flat_list_cell(table.at[i, 'videos'])
        keep = [j for j, v in enumerate(vids) if v not in gone]
        if len(keep) == len(vids):
            continue
        for c in FLAT + NESTED:
            cell = add_video._parse_flat_list_cell(table.at[i, c]) if c in FLAT else \
                add_video._safe_literal_eval(table.at[i, c], [])
            cell = [cell[j] for j in keep if j < len(cell)]
            table.at[i, c] = (add_video.compact_flat_list if c in FLAT else add_video.compact_nested_list)(cell)
        taken += len(vids) - len(keep)
        if not keep:
            empty.append(i)
    table = table.drop(index=empty).reset_index(drop=True)
    renumber_ids(table)
    return table, taken


def forget_in_copies(gone, files):
    """The videos gone (taken out of mapping.csv) out of every mapping-NAME.csv too, as the hub's merge would bring
    them back as new videos of that person's file: 2026-12-02 its merge (fd8bb4f0) put back the 273 videos and 9 rows
    two pushes had taken out (6ba8e595, 952fdc3c), and 5 videos on 2026-10-24 (2ff69666). A file of this folder (in
    files, or LOCAL_MAPPINGS) is changed here, under its lock the caller holds; GitHub's other ones only in the
    commit. Returns {name: (blob, entries taken out)} of the files that had any."""
    names = [n for n in git('ls-tree', '--name-only', 'origin/main').split() if re.fullmatch(r'mapping-[^/]+\.csv', n)]
    names += [n for n in LOCAL_MAPPINGS if os.path.exists(n) and n not in names]
    out = {}
    for name in names:
        here = name in files or name in LOCAL_MAPPINGS
        table = add_video.load_csv(name) if here else pd.read_csv(io.StringIO(git('show', f'origin/main:{name}')))
        table, taken = without_videos(table, gone)
        if not taken:
            continue
        path = name if here else os.path.join(git('rev-parse', '--absolute-git-dir'), f'forget-{name}')
        add_video.save_csv(table, path)
        out[name] = (git('hash-object', '-w', path), taken)
        if not here:
            os.remove(path)
    return out


def mapping_base():
    """The mapping.csv this machine last pushed (a git object): GitHub's changes are those made since. Before the
    first record (record_pushed), the last mapping commit from here."""
    path = os.path.join(git('rev-parse', '--absolute-git-dir'), 'mapping-pushed')
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    commit = git('log', '-1', '-E', '--format=%H', '--grep=^(Update mapping.csv|Traffic index)', 'origin/main', '--',
                 MAPPING)
    return f'{commit}:{MAPPING}' if commit else ''


MAPPING = os.path.basename(add_video.FILE_PATH)
FLAT, NESTED = ('videos', 'vehicle_type', 'upload_date', 'channel'), ('time_of_day', 'start_time', 'end_time')


def add_videos(df, have, other, source, only=None):
    """The videos of mapping table other that df lacks (or only those of only), added to the row of the same
    locality, state and country, else as a new row. Returns (df, ["video (locality, from source)"]); have grows.
    A video in several rows of other comes with all of them (2026-11-14: 42d621bd took 3QQxRgd3B0Q's Girvan row of
    Olena's file but not its Maybole one, and o8WYso-WtVs without her new row Cairnryan)."""
    added = []
    wanted = {v for cell in other['videos'] for v in add_video._parse_flat_list_cell(cell)
              if v not in have and (only is None or v in only)}
    for _, r in other.iterrows():
        cells = {c: add_video._parse_flat_list_cell(r[c]) for c in FLAT}
        cells.update({c: add_video._safe_literal_eval(r[c], []) for c in NESTED})
        new = [i for i, v in enumerate(cells['videos']) if v in wanted]
        if not new:
            continue
        state = '' if pd.isna(r['state']) else r['state']
        hit = df.index[(df['locality'] == r['locality']) & (df['country'] == r['country'])
                       & (df['state'].fillna('') == state)]
        if len(hit):
            i = hit[0]
            for c in FLAT:
                df.at[i, c] = add_video.compact_flat_list(add_video._parse_flat_list_cell(df.at[i, c])
                                                          + [cells[c][k] for k in new])
            for c in NESTED:
                df.at[i, c] = add_video.compact_nested_list(add_video._safe_literal_eval(df.at[i, c], [])
                                                            + [cells[c][k] for k in new])
        else:
            row = r.to_dict()
            row.update({c: add_video.compact_flat_list([cells[c][k] for k in new]) for c in FLAT})
            row.update({c: add_video.compact_nested_list([cells[c][k] for k in new]) for c in NESTED})
            row['id'] = int(pd.to_numeric(df['id'], errors='coerce').max()) + 1
            df = pd.concat([df, pd.DataFrame([row])[df.columns]], ignore_index=True)
        added += [f"{cells['videos'][k]} ({r['locality']}, from {source})" for k in new]
    have |= wanted
    return df, added


def video_segments(df):
    """{(video, (locality, state, country)): ((times of day, starts, ends), row index, its place in the row)}: one
    entry per row a video is in (2026-11-14: keyed by video alone, 19 of Shadab's 242 cut corrections in 4f23c62b,
    all of videos in several rows, were not taken in)."""
    out = {}
    for i, r in df.iterrows():
        nested = [add_video._safe_literal_eval(r[c], []) for c in NESTED]
        place = (r['locality'], '' if pd.isna(r['state']) else r['state'], r['country'])
        for k, v in enumerate(add_video._parse_flat_list_cell(r['videos'])):
            out[(v, place)] = (tuple(tuple(x[k]) if k < len(x) else () for x in nested), i, k)
    return out


def pull_github_mapping(df, have, base=None, there='origin/main'):
    """What reached mapping.csv on GitHub since this machine last pushed it (mapping_base), taken in here before it
    is pushed again, which would otherwise undo it: the videos added there (user, 2026-10-14), and the segment times
    changed there of a video left as it was here (user, 2026-10-21: Shadab's cut times split segments). A video
    changed on both sides stays as it is here, and one taken out here since does not come back. Call with git
    fetched. Returns (df, [what was taken in, or kept as here])."""
    global merged_with
    base, blob = base or mapping_base(), git('rev-parse', f'{there}:{MAPPING}')
    if not base or git('rev-parse', base) == blob:
        merged_with = blob
        return df, []
    videos = lambda t: {v for cell in t['videos'] for v in add_video._parse_flat_list_cell(cell)}  # noqa: E731
    remote = pd.read_csv(io.StringIO(git('show', f'{there}:{MAPPING}')))
    old = pd.read_csv(io.StringIO(git('show', base)))
    df, taken = add_videos(df, have, remote, 'GitHub', only=videos(remote) - videos(old))
    was, now, here = video_segments(old), video_segments(remote), video_segments(df)
    for key, (segs, _, _) in now.items():
        v = key[0]
        if key not in was or key not in here or segs in (was[key][0], here[key][0]):
            continue
        if here[key][0] != was[key][0]:
            taken.append(f'{v} (its segments changed here and on GitHub: kept as here)')
            continue
        i, k = here[key][1], here[key][2]
        for c, val in zip(NESTED, segs):
            cell = add_video._safe_literal_eval(df.at[i, c], [])
            cell[k] = list(val)
            df.at[i, c] = add_video.compact_nested_list(cell)
        taken.append(f'{v} (segments from GitHub)')
    # an entry taken out on GitHub and left as it was here goes here too (2026-11-14: Shadab removed j9cvkgja00A from
    # Wilhelmsdorf in 4f23c62b and only his segment changes were taken in); a row left empty goes when GitHub lacks it
    drop = {}
    moved = {key[0] for key in now if key not in was and key not in here}  # put in another row there: not taken in
    for key, (segs, i, k) in here.items():
        if key in was and key not in now:
            if key[0] in moved:
                taken.append(f'{key[0]} (moved to another row on GitHub: kept as here, move it by hand)')
                continue
            if segs != was[key][0]:
                taken.append(f'{key[0]} (removed from {key[1][0]} on GitHub, changed here: kept as here)')
                continue
            drop.setdefault(i, []).append(k)
            taken.append(f'{key[0]} (removed from {key[1][0]} as on GitHub)')
    places = {(r.locality, '' if pd.isna(r.state) else r.state, r.country) for r in remote.itertuples()}
    empty = []
    for i, ks in drop.items():
        for c in FLAT + NESTED:
            parse = add_video._parse_flat_list_cell if c in FLAT else lambda s: add_video._safe_literal_eval(s, [])
            cell = parse(df.at[i, c])
            cell = [x for j, x in enumerate(cell) if j not in ks]
            df.at[i, c] = (add_video.compact_flat_list if c in FLAT else add_video.compact_nested_list)(cell)
        r = df.loc[i]
        if not add_video._parse_flat_list_cell(r['videos']) and \
                (r['locality'], '' if pd.isna(r['state']) else r['state'], r['country']) not in places:
            empty.append(i)
    if empty:  # ids 1..n again: its callers save it only when something was taken in (2026-12-03: cb49da93 kept a gap)
        df = df.drop(index=empty).reset_index(drop=True)
        renumber_ids(df)
    merged_with = blob
    return df, taken


def mapping_changes():
    """The commit description of a mapping push: the videos added, changed (times, day/night, locality) or removed
    against GitHub's mapping.csv, by channel (user, 2026-10-14). Call with git fetched."""
    def per_video(t):
        out = {}
        for r in t.itertuples():
            vids = add_video._parse_flat_list_cell(r.videos)
            chans = add_video._parse_flat_list_cell(r.channel)
            nested = {c: add_video._safe_literal_eval(getattr(r, c), []) for c in NESTED}
            for k, v in enumerate(vids):
                place = (r.locality, None if pd.isna(r.state) else r.state, r.country)
                out.setdefault(v, [chans[k] if k < len(chans) else '', set()])[1].add(
                    (place, *(str(nested[c][k]) if k < len(nested[c]) else '' for c in NESTED)))
        return out
    try:
        there = per_video(pd.read_csv(io.StringIO(git('show', f'origin/main:{MAPPING}'))))
    except (ValueError, pd.errors.ParserError):
        return ''
    here = per_video(add_video.load_csv(add_video.FILE_PATH))
    names = {cid: name for cid, name in ps._channel_folders().items()}
    by_channel, totals = {}, {'added': 0, 'changed': 0, 'removed': 0}
    for v in here.keys() | there.keys():
        kind = 'added' if v not in there else 'removed' if v not in here else \
            'changed' if here[v][1] != there[v][1] else None
        if kind:
            cid = (here.get(v) or there[v])[0]
            counts = by_channel.setdefault(names.get(cid, cid or 'unknown channel'), {})
            counts[kind] = counts.get(kind, 0) + 1
            totals[kind] += 1
    if not by_channel:
        return ''
    head = ', '.join(f'{n} video{"s" if n > 1 else ""} {k}' for k, n in totals.items() if n) \
        + f', from {len(by_channel)} channel{"s" if len(by_channel) > 1 else ""}:'
    return head + ''.join(f"\n- {name}: " + ', '.join(f'{n} {k}' for k, n in counts.items())
                          for name, counts in sorted(by_channel.items(), key=lambda x: -sum(x[1].values())))


def drop_empty_rows(df):
    """The rows with no videos left taken out, ids 1..n again: a row emptied on GitHub stayed, as GitHub still had
    it (2026-12-20: Wuxi, after Shadab took its one video out in 1c775071; user: "Yes, remove it"). Returns (df,
    ["locality (row emptied: taken out)"])."""
    empty = [i for i, cell in df['videos'].items() if not add_video._parse_flat_list_cell(cell)]
    if not empty:
        return df, []
    gone = [f"{df.at[i, 'locality']} (row with no videos: taken out)" for i in empty]
    df = df.drop(index=empty).reset_index(drop=True)
    renumber_ids(df)
    return df, gone


def renumber_ids(df):
    """Each row's id its place again, 1..n, when removed rows left gaps (user, 2026-10-19: 4190 ids did not match);
    returns how many changed."""
    want = list(range(1, len(df) + 1))
    changed = sum(int(a) != b for a, b in zip(df['id'], want))
    if changed:
        df['id'] = want
    return changed


def reviewers_file():
    """[the file saying which videos Shadab or Olena added here (contributors.note_reviewer)], [] before the first."""
    name = os.path.relpath(contributors.REVIEWERS_FILE, common.root_dir)
    return [name] if os.path.exists(contributors.REVIEWERS_FILE) else []


def push_mapping(title='Update mapping.csv: reviewed batches', extra=()):
    """mapping.csv as it is here, with what reached GitHub meanwhile taken in first, pushed to GitHub with the files
    extra (the traffic index job: its log). Returns a message."""
    with ps.plan_lock(add_video.FILE_PATH), contextlib.ExitStack() as held:  # not halfway through an Apply
        for n in LOCAL_MAPPINGS:  # the add_video form's file, as commit_to_github may take removed videos out of it
            if os.path.exists(n):
                held.enter_context(ps.plan_lock(n))
        git('fetch', '-q', 'origin', 'main')
        df = add_video.load_csv(add_video.FILE_PATH)
        have = {v for cell in df['videos'] for v in add_video._parse_flat_list_cell(cell)}
        df, pulled = pull_github_mapping(df, have)
        df, emptied = drop_empty_rows(df)
        pulled += emptied
        if renumber_ids(df) or pulled:
            add_video.save_csv(df, add_video.FILE_PATH)
        body = mapping_changes()
        commit = commit_to_github([MAPPING, *extra, *reviewers_file()], title + (f'\n\n{body}' if body else ''))
    first = f'From GitHub first: {"; ".join(pulled[:10])}{" …" if len(pulled) > 10 else ""}. ' if pulled else ''
    return first + (f'Pushed the mapping to GitHub (commit {commit[:8]}).' if commit else
                    'Nothing to push: GitHub has this mapping already.')


# mapping-NAME files written on this machine (the add_video form served here, tmux addvideo; user, 2026-11-28): merged
# from this folder, not GitHub's copy, and pushed with the merged mapping like the others
LOCAL_MAPPINGS = ('mapping-pavlo.csv',)


def merge_mapping_files():
    """The videos of GitHub's mapping-NAME.csv files (Olena's) that mapping.csv lacks, added to it: to the row of
    the same locality, state and country, else as a new row; a video the mapping has stays as it is here. Then each
    mapping-NAME.csv becomes a copy of the merged mapping (user, 2026-10-11) and all are pushed in one commit.
    Returns a message."""
    local = [n for n in LOCAL_MAPPINGS if os.path.exists(n)]
    with ps.plan_lock(add_video.FILE_PATH), contextlib.ExitStack() as held:
        for n in local:  # the add_video form saves under the same lock (add_video.mapping_lock)
            held.enter_context(ps.plan_lock(n))
        git('fetch', '-q', 'origin', 'main')
        names = [n for n in git('ls-tree', '--name-only', 'origin/main').split()
                 if re.fullmatch(r'mapping-[^/]+\.csv', n)]
        names += [n for n in local if n not in names]
        df = add_video.load_csv(add_video.FILE_PATH)
        have = {v for cell in df['videos'] for v in add_video._parse_flat_list_cell(cell)}
        df, pulled = pull_github_mapping(df, have)
        added = []
        for name in names:
            theirs = pd.read_csv(name if name in local else io.StringIO(git('show', f'origin/main:{name}')))
            df, more = add_videos(df, have, theirs, name)
            added += more
        df, emptied = drop_empty_rows(df)
        pulled += emptied
        if renumber_ids(df) or pulled or added:
            add_video.save_csv(df, add_video.FILE_PATH)
        for name in names:
            shutil.copyfile(add_video.FILE_PATH, name)
        what = f'{len(added)} new videos from ' + ', '.join(names) if added else 'no new videos in ' + ', '.join(names)
        body = mapping_changes()
        commit = commit_to_github([MAPPING, *names, *reviewers_file()],
                                  f'Update mapping.csv: {what}; ' + ', '.join(names)
                                  + ' to match it' + (f'\n\n{body}' if body else ''))
    return ((f'From GitHub first: {"; ".join(pulled[:10])}{" …" if len(pulled) > 10 else ""}. ' if pulled else '')
            + f'Merged {what}' + (': ' + ', '.join(added[:20]) + (' …' if len(added) > 20 else '') if added else '')
            + (f'. Pushed (commit {commit[:8]}).' if commit else '. GitHub had all of it already.'))


def form_saves(videos):
    """{video: the csv text of its rows at its last form save} from the form's log (add_video.FORM_ROWS, kept
    since 2026-12-22), for those of videos it has."""
    out, videos = {}, set(videos)
    if not videos:
        return out
    try:
        with open(add_video.FORM_ROWS, encoding='utf-8') as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get('video') in videos:
                    out[e['video']] = e['csv']
    except OSError:
        pass
    return out


def restore_lost():
    """The videos the hub lists as lost (saved by the form, in no mapping file: a mapping correction copied
    mapping.csv over mapping-pavlo.csv before the Merge; user, 2026-12-22) put back into mapping-pavlo.csv from the
    form's log as last saved, then merged and pushed as by the Merge button. Returns a message."""
    try:
        with open(ADDED) as f:
            lost = json.load(f).get('lost', [])
    except (OSError, ValueError):
        lost = []
    name = LOCAL_MAPPINGS[0]
    with ps.plan_lock(add_video.FILE_PATH), ps.plan_lock(name):
        have = set()
        for path in (add_video.FILE_PATH, name):
            have |= {v for cell in add_video.load_csv(path)['videos'] for v in add_video._parse_flat_list_cell(cell)}
        lost = [v for v in lost if v not in have]
        saves = form_saves(lost)
        if not saves:
            were = 'were' if len(lost) > 1 else 'was'
            return 'Nothing to restore: ' + (f'{", ".join(lost)} {were} saved before the form kept its log: enter '
                                             'again in the form.' if lost else 'no video is lost now.')
        df = add_video.load_csv(name)
        mine = {v for cell in df['videos'] for v in add_video._parse_flat_list_cell(cell)}
        restored = []
        for video, text in saves.items():
            df, more = add_videos(df, mine, pd.read_csv(io.StringIO(text)), 'the form log', only={video})
            restored += more
        add_video.save_csv(df, name)
    msg = merge_mapping_files()
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboards',
                                                 'added_videos.py')], capture_output=True)  # the warning goes
    left = [v for v in lost if v not in saves]
    return (f'Restored {len(restored)}: ' + ', '.join(restored)
            + (f'. Not in the form log (enter again): {", ".join(left)}' if left else '') + f'. {msg}')


@app.route('/restore_lost', methods=['POST'])
def restore_lost_route():
    try:
        return jsonify(ok=True, msg=restore_lost())
    except subprocess.CalledProcessError as e:
        return jsonify(ok=False, msg=f'Push failed: {(e.stderr or e.stdout or str(e)).strip()[-500:]}')


@app.route('/lessons')
def lessons():
    """The review-lessons check's findings (review_lessons_check.md, written by the scheduled Claude task on this
    machine), then the report it reads (review_lessons.md)."""
    parts = []
    for name in ('review_lessons_check.md', 'review_lessons.md'):
        try:
            with open(os.path.join(rc.ROOT, name)) as f:
                parts.append(f.read())
        except OSError:
            parts.append(f'({name}: not written yet)')
    return render_template_string('<pre style="font:13px ui-monospace,monospace;white-space:pre-wrap;margin:24px;'
                                  'max-width:1000px">{{ text }}</pre>', text='\n\n---\n\n'.join(parts))


@app.route('/fetch_batches', methods=['POST'])
def fetch_batches():
    """Start a sync of the workers' batches (sync_workers.py, as the hourly one does) and come back to the list."""
    log = open(os.path.join(rc.ROOT, 'fetch_batches.log'), 'a')
    subprocess.Popen([sys.executable, 'sync_workers.py'], stdout=log, stderr=subprocess.STDOUT,
                     cwd=os.path.dirname(os.path.abspath(__file__)))
    return jsonify(ok=True, msg='Fetching new batches from all machines: reload this page in a few minutes to see '
                                'them.')


@app.route('/push_mapping', methods=['POST'])
@app.route('/merge_mapping', methods=['POST'])
def push_mapping_route():
    try:
        return jsonify(ok=True, msg=merge_mapping_files() if request.path == '/merge_mapping' else push_mapping())
    except subprocess.CalledProcessError as e:
        return jsonify(ok=False, msg=f'Push failed: {(e.stderr or e.stdout or str(e)).strip()[-500:]}')


if __name__ == '__main__':
    app.run(host=HOST, port=PORT, debug=False)

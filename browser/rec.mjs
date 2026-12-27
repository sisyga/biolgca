import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
const D='/tmp/w/web/py/';
const { loadPyodide } = await import(pathToFileURL('/tmp/w/dist/pyodide/pyodide.mjs'));
const py = await loadPyodide({ indexURL: '/tmp/w/dist/pyodide/' });
await py.loadPackage(['numpy','scipy','tqdm','threadpoolctl']);
py.unpackArchive(fs.readFileSync('/tmp/w/wheels/biolgca-2.2.0-py3-none-any.whl').buffer.slice(0), 'zip');
py.FS.writeFile('/home/pyodide/browser.py', fs.readFileSync('/tmp/w/src/browser.py','utf8'));
const out = await py.runPythonAsync(`
import sys, json, time, asyncio, site
import browser
from lgca.studio import gallery
res={}
def get(p, m='GET', b=b'', q={}):
    r=browser.request(m,p,q,b); assert r[0]==200,(p,r[2][:300]); return r[2]
for p in ('catalogue','gallery','lessons','start'): get(p)
got=[]
c=browser.Connection('k', got.append)
s=c.session
for g in json.loads(get('gallery')):
    d=json.loads(get('gallery/'+g['id'])); b=json.dumps({'document':d}).encode()
    r=s.answer({'type':'sync','id':1,'document':d,'restart':True}); assert r['ok'],r
    s.model.step(); t=time.time(); n=0
    if g['id'].startswith('start:'):
        while time.time()-t<1.0: s._advance(); n+=1
        res[g['id']]=round(n/(time.time()-t),1)
    for k in ('network','operators/describe','export/python','export/model','export/project'): get(k,'POST',b)
    s.answer({'type':'anatomy','id':2}); s.answer({'type':'inspect','id':3,'node':0})
    get('session/k/state.npz'); get('session/k/timeseries.csv')
d=json.loads(get('gallery/start:flocking'))
r=json.loads(get('sweep','POST',json.dumps({'document':d,'changes':{d['model']['dynamics']['operators'][0]['_id']+'.parameters.beta':[0.2,1.5]},'seeds':2,'steps':20}).encode()))
t=time.time()
while browser.sweeps[r['id']].status=='running': await asyncio.sleep(.02)
res['sweep']=(browser.sweeps[r['id']].status, round(time.time()-t,2), [x['error'] for x in browser.sweeps[r['id']].rows], get('sweep/'+r['id']+'.csv').decode())
mods=sorted({m.__file__ for m in list(sys.modules.values()) if getattr(m,'__file__',None)})
json.dumps({'res':res,'mods':mods})
`);
const o=JSON.parse(out); console.log(o.res); fs.writeFileSync('/tmp/w/mods.json', JSON.stringify(o.mods));
const so=o.mods.filter(m=>m.endsWith('.so')); console.log(o.mods.length, so.length);
let n=0; for (const s of so) n+=py.FS.stat(s).size; console.log('so MB', n/1e6);
console.log(py.runPython(`import site,os; [d for d in os.listdir(site.getsitepackages()[0])]`).toString());
process.exit(0);

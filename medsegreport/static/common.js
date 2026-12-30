/* Shared helpers for the user page and the training page. */
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

/* 访问令牌：服务端设置 MEDSEGREPORT_WEB_TOKEN 后自动启用（见 README「安全提示」）。 */
const WEB_TOKEN_KEY = 'msr-web-token';
function webToken(){ return localStorage.getItem(WEB_TOKEN_KEY) || ''; }
function withToken(url){
  const t = webToken();
  if(!t || url.includes('token=')) return url;
  return url + (url.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(t);
}
function showAuthOverlay(){
  if(document.getElementById('msr-auth-overlay')) return;
  const wrap = document.createElement('div');
  wrap.id = 'msr-auth-overlay';
  wrap.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.45);display:flex;align-items:center;justify-content:center;z-index:9999;';
  wrap.innerHTML = `<div style="background:#fff;padding:20px 24px;border-radius:10px;max-width:420px;">
    <h3 style="margin:0 0 8px">需要访问令牌</h3>
    <p class="muted" style="margin:0 0 12px">服务端已启用访问令牌（MEDSEGREPORT_WEB_TOKEN），请输入后继续。</p>
    <input id="msr-auth-token" type="password" style="width:100%" placeholder="访问令牌">
    <div style="margin-top:12px;text-align:right">
      <button onclick="(function(){const t=document.getElementById('msr-auth-token').value.trim();if(!t)return;localStorage.setItem('msr-web-token',t);location.reload();})()">确认</button>
    </div></div>`;
  document.body.appendChild(wrap);
}
(function(){
  const origFetch = window.fetch.bind(window);
  window.fetch = (input, init) => {
    if(typeof input === 'string'){
      const t = webToken();
      if(t) input = withToken(input);
    }
    return origFetch(input, init).then(r => {
      if(r && r.status === 401) showAuthOverlay();
      return r;
    });
  };
})();

/* 同名模型取最新版本（v0.2.0 > v0.1.0）：页面上模型只按名称直接选择。 */
function latestModels(models){
  const cmp = (a, b) => {
    const pa = String(a).split('.').map(n => parseInt(n, 10) || 0);
    const pb = String(b).split('.').map(n => parseInt(n, 10) || 0);
    for(let i = 0; i < Math.max(pa.length, pb.length); i++){
      if((pa[i] || 0) !== (pb[i] || 0)) return (pa[i] || 0) - (pb[i] || 0);
    }
    return 0;
  };
  const out = {};
  for(const m of models || []){
    const cur = out[m.name];
    if(!cur || cmp(m.version, cur.version) > 0) out[m.name] = m;
  }
  return out;
}

/* 模型显示名：display_name 非空时显示「中文名（原名）」，否则显示原名。 */
function modelLabel(m){
  return m && m.display_name ? `${m.display_name}（${m.name}）` : (m ? m.name : '');
}

async function api(url, opts){
  const r = await fetch(url, opts);
  const j = await r.json().catch(() => ({}));
  if(!r.ok) throw new Error(j.detail || r.status);
  return j;
}

/* Poll a background job, render status into `el`, and call onJob(job) on every update. */
let _jobTimer = null;
function watchJob(job, el, onJob){
  const render = j => {
    el.innerHTML = `<span class="pill status-${esc(j.status)}">${esc(j.status)}</span> ${esc(j.task)}` +
      (j.result && j.result.progress ? `<div class="muted">进度 ${esc(j.result.progress)}</div>` : '') +
      (j.error ? `<pre>${esc(j.error)}</pre>` : '');
    onJob && onJob(j);
  };
  if(job.status === 'running'){
    render(job);
    if(_jobTimer) clearTimeout(_jobTimer);
    _jobTimer = setTimeout(async () => {
      try{ watchJob(await api('/api/jobs/' + encodeURIComponent(job.job)), el, onJob); }
      catch(e){ el.textContent = e.message; }
    }, 1500);
  } else {
    render(job);
  }
}

/* Submit a form-backed job request and start watching it. */
async function startJob(url, body, el, onJob){
  try{ watchJob(await api(url, {method:'POST', body}), el, onJob); }
  catch(e){ el.innerHTML = '<span class="pill status-failed">failed</span> ' + esc(e.message); }
}

/* 页内提示条（替代原生 alert），3 秒后自动消失。 */
let _toastTimer = null;
function toast(msg){
  let bar = document.getElementById('msr-toast');
  if(!bar){
    bar = document.createElement('div');
    bar.id = 'msr-toast';
    bar.style.cssText = 'position:fixed;top:16px;left:50%;transform:translateX(-50%);background:#333;color:#fff;padding:10px 18px;border-radius:8px;z-index:10000;font-size:14px;max-width:70%;box-shadow:0 2px 10px rgba(0,0,0,.25);';
    document.body.appendChild(bar);
  }
  bar.textContent = msg;
  bar.style.display = 'block';
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => { bar.style.display = 'none'; }, 3000);
}
